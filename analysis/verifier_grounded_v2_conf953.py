
# Repo root resolution (added by public-release scrub)
from pathlib import Path as _Path
REPO_ROOT = _Path(__file__).resolve().parents[1]

"""Verifier-grounded analysis v2: rigorous functional correctness for HumanEval+,
permissive last-number + boxed heuristic for MATH, answer-index match for MMLU-Pro.

Improvements over v1:
  - HumanEval+: runs the actual evalplus canonical test harness (check function)
    instead of merely checking that the code parses. This gives true
    functional-correctness pass rates.
  - MATH: adds multiple extraction patterns (\\boxed, inline $NUM$, last numeric,
    trailing =) and compares via SymPy with simplify.
  - Outputs per-source + aggregate pass rates.

Run time: ~20-30 min (each HumanEval+ test exec is ~1s in subprocess sandbox).
"""
from __future__ import annotations
import json
import re
import subprocess
import sys
from pathlib import Path
from collections import defaultdict

OUT_DIR = REPO_ROOT / "out/verifier_grounded_v2_conf953"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CORPUS = [json.loads(l) for l in open(REPO_ROOT / "out/student_conf953/ood_confirmatory_953.jsonl")]
STUDENT_DIR = REPO_ROOT / "out/student_conf953"
ARMS = ["base", "groupa", "groupb", "gen1", "gen1continue", "gen1p5", "gen1p5continue", "gen1p5confidence"]

arm_outputs = {}
for arm in ARMS:
    path = STUDENT_DIR / f"student_{arm}.jsonl"
    arm_outputs[arm] = {r["event_id"]: r["student_output"] for r in (json.loads(l) for l in path.read_text().splitlines() if l.strip())}

# Load HumanEval+ harness
from evalplus.data import get_human_eval_plus
HE_TASKS = get_human_eval_plus()


def extract_code(text: str) -> str | None:
    """Extract first Python code block or fallback to def-body."""
    m = re.search(r"```(?:python)?\s*\n(.+?)\n```", text, re.DOTALL)
    if m:
        return m.group(1)
    m = re.search(r"(def\s+\w+.+?)(?=\n\n|\Z)", text, re.DOTALL)
    if m:
        return m.group(1)
    return None


def verify_humaneval(output: str, record: dict) -> bool:
    """Use the evalplus canonical test harness. Extract code, exec with test
    block, invoke check(entry_point). Return True iff no assertion fires."""
    task_id = record.get("_task_id")
    if not task_id or task_id not in HE_TASKS:
        return False
    task = HE_TASKS[task_id]
    code = extract_code(output)
    if not code:
        return False
    entry = task["entry_point"]
    test_code = task.get("test", "")
    if not test_code:
        return False
    # Build harness: student code + test definition + call check(entry)
    harness = f"{code}\n\n{test_code}\n\ncheck({entry})\n"
    try:
        result = subprocess.run(
            ["python3", "-c", harness],
            capture_output=True, timeout=10, text=True,
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, Exception):
        return False


def verify_math(output: str, record: dict) -> bool:
    """Extract numeric / symbolic final answer. Multi-pattern + SymPy."""
    gt = (record.get("_gt_answer") or "").strip()
    if not gt:
        return False
    # Try multiple extraction patterns, return first that simplifies to GT
    patterns = [
        r"\\boxed\{([^}]+)\}",
        r"\$\\?boxed\{([^}]+)\}\$",
        r"(?:final answer|answer)(?:\s*is)?\s*[:=]?\s*\$?([^.\n\$]+?)\$?(?:\.|$)",
        r"\$([-+]?\d+(?:\.\d+)?(?:/\d+)?)\$",
        r"\$\\frac\{(\d+)\}\{(\d+)\}\$",
        r"= ([-+]?\d+(?:\.\d+)?(?:/\d+)?)(?:\s*\.?\s*$|\s*\.?\n)",
        r"([-+]?\d+(?:\.\d+)?(?:/\d+)?)\s*\.?\s*$",  # last-line number
    ]
    candidates = []
    for p in patterns:
        for m in re.finditer(p, output, re.MULTILINE):
            if len(m.groups()) == 2:  # frac case
                candidates.append(f"{m.group(1)}/{m.group(2)}")
            else:
                candidates.append(m.group(1).strip())
    if not candidates:
        return False
    # Try SymPy equality
    try:
        import sympy
        from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application
        transformations = standard_transformations + (implicit_multiplication_application,)
        def clean(s):
            return s.replace("\\frac", "").replace("{", "(").replace("}", ")").replace("\\", "").replace("$", "").strip()
        gt_expr = parse_expr(clean(gt), transformations=transformations)
        for cand in candidates:
            try:
                c_expr = parse_expr(clean(cand), transformations=transformations)
                if sympy.simplify(gt_expr - c_expr) == 0:
                    return True
            except Exception:
                if clean(cand) == clean(gt):
                    return True
        return False
    except Exception:
        # Fallback: plain string match against any candidate
        return any(c.strip() == gt.strip() for c in candidates)


def verify_mmlu(output: str, record: dict) -> bool:
    """Same as v1 — robust letter extraction."""
    gt_idx = record.get("_gt_answer_idx")
    if gt_idx is None:
        return False
    gt_letter = chr(ord("A") + gt_idx)
    patterns = [
        r"(?:answer|choose|correct)[^\w]*(?:is|=|:)?[^\w]*\(?([A-J])\)?\b",
        r"\*\*([A-J])\*\*",
        r"(?:^|\n)\s*\(?([A-J])\)?\b",
        r"\b([A-J])\b",
    ]
    for p in patterns:
        m = re.search(p, output, re.IGNORECASE)
        if m:
            return m.group(1).upper() == gt_letter
    return False


# ── Run ─────────────────────────────────────────────────────────────────────
results = defaultdict(lambda: defaultdict(lambda: {"total": 0, "correct": 0}))

for record in CORPUS:
    eid = record["_record_id"]
    source = record["_corpus_source"]
    if not record.get("_verifier_grounded"):
        continue
    if source.startswith("MATH"):
        verifier, bucket = verify_math, "MATH"
    elif source.startswith("HumanEval"):
        verifier, bucket = verify_humaneval, "HumanEval+"
    elif source.startswith("BigCode"):
        # BigCodeBench: skip — requires separate test harness not loaded here
        continue
    elif source.startswith("MMLU"):
        verifier, bucket = verify_mmlu, "MMLU-Pro"
    else:
        continue

    for arm in ARMS:
        if eid not in arm_outputs[arm]:
            continue
        passed = verifier(arm_outputs[arm][eid], record)
        results[arm][bucket]["total"] += 1
        if passed:
            results[arm][bucket]["correct"] += 1
        results[arm]["ALL"]["total"] += 1
        if passed:
            results[arm]["ALL"]["correct"] += 1


# ── Report ──────────────────────────────────────────────────────────────────
print(f"\n=== VERIFIER-GROUNDED v2 RESULTS (conf-953) ===\n")
print(f"{'Arm':<22} {'ALL':>12} {'MATH':>10} {'HEval+':>10} {'MMLU-Pro':>10}")
for arm in ARMS:
    def pct(d):
        return f"{d['correct']}/{d['total']}={100*d['correct']/max(d['total'],1):.1f}%"
    print(f"{arm:<22} {pct(results[arm]['ALL']):>12} {pct(results[arm]['MATH']):>10} {pct(results[arm]['HumanEval+']):>10} {pct(results[arm]['MMLU-Pro']):>10}")

summary = {arm: {src: dict(v) for src, v in results[arm].items()} for arm in ARMS}
(OUT_DIR / "per_arm_summary.json").write_text(json.dumps(summary, indent=2))
print(f"\nwrote → {OUT_DIR}/per_arm_summary.json")
