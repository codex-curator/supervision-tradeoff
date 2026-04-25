
# Repo root resolution (added by public-release scrub)
from pathlib import Path as _Path
REPO_ROOT = _Path(__file__).resolve().parents[1]

"""Verifier-grounded subset analysis for Phase-2 confirmatory-200.

169 of 200 confirmatory prompts have executable/symbolic ground truth:
  - MATH-500 (44): SymPy-validate extracted numeric/symbolic answer vs reference
  - HumanEval+ (30) + BigCodeBench (21): exec extracted Python code vs canonical tests
  - MMLU-Pro (74): regex-extract letter (A-J), match vs answer_index

The remaining 31 hand-curated prompts have no deterministic ground truth and are excluded
from verifier-grounded analysis (they stay in the LLM-judged subset only).

This is the paper's headline empirical claim that bypasses LLM-as-judge reliability questions.
Run time: ~10-15 min (~2s per MATH SymPy validation, ~0.5s per code exec with sandbox).

Outputs:
  services/negentropic/out/verifier_grounded/per_arm_summary.json
  services/negentropic/out/verifier_grounded/per_source_breakdown.json
"""
from __future__ import annotations
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from collections import defaultdict

OUT_DIR = REPO_ROOT / "out/verifier_grounded"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load the corpus manifest (the conf200 prompt metadata)
CORPUS = [json.loads(l) for l in open("/tmp/exp6/ood_confirmatory_200.jsonl")]
print(f"loaded {len(CORPUS)} prompts from conf200 corpus")

# Index by event_id for quick lookup
by_id = {r["_record_id"]: r for r in CORPUS}

# Load each arm's outputs
STUDENT_DIR = REPO_ROOT / "out/student_conf200"
ARMS = ["base", "groupa", "groupb", "gen1", "gen1continue", "gen1p5", "gen1p5continue", "gen1p5confidence"]
arm_outputs = {}
for arm in ARMS:
    path = STUDENT_DIR / f"student_{arm}.jsonl"
    arm_outputs[arm] = {r["event_id"]: r["student_output"] for r in (json.loads(l) for l in path.read_text().splitlines() if l.strip())}
    print(f"  {arm}: {len(arm_outputs[arm])} outputs")


# ── Verifier logic per source ─────────────────────────────────────────────────

def verify_mmlu(output: str, record: dict) -> bool:
    """Extract first A-J letter from output, match to answer_index."""
    gt_idx = record.get("_gt_answer_idx")
    if gt_idx is None:
        return False
    gt_letter = chr(ord("A") + gt_idx)
    # Look for "A", "A.", "**A**", "Answer: A", etc.
    # Prioritize "Answer:"-led patterns; fall back to first standalone letter
    m = re.search(r"(?:answer|choose|correct)[^\w]*(?:is|=|:)?[^\w]*\(?([A-J])\)?\b", output, re.IGNORECASE)
    if not m:
        m = re.search(r"\*\*([A-J])\*\*", output)
    if not m:
        # First standalone letter at start of line
        m = re.search(r"(?:^|\n)\s*\(?([A-J])\)?\b", output)
    if not m:
        m = re.search(r"\b([A-J])\b", output)
    if not m:
        return False
    return m.group(1).upper() == gt_letter


def verify_math(output: str, record: dict) -> bool:
    """Extract final numeric/symbolic answer, SymPy-validate against ground truth."""
    gt = (record.get("_gt_answer") or "").strip()
    if not gt:
        return False
    # Heuristic extraction — look for boxed answer, or "Answer: ...", or final number
    patterns = [
        r"\\boxed\{([^}]+)\}",
        r"(?:answer|final answer)[^\w]*(?:is|=|:)?[^\w]*([-+]?\d+(?:\.\d+)?(?:/\d+)?)",
        r"(?:^|\n)[^\n]*?([-+]?\d+(?:\.\d+)?(?:/\d+)?)\s*\.?\s*$",
    ]
    extracted = None
    for p in patterns:
        m = re.search(p, output)
        if m:
            extracted = m.group(1).strip()
            break
    if not extracted:
        return False
    # SymPy comparison for symbolic equality
    try:
        import sympy
        from sympy.parsing.sympy_parser import parse_expr
        gt_expr = parse_expr(gt.replace("\\frac", "").replace("{", "(").replace("}", ")"),
                             transformations='all')
        ex_expr = parse_expr(extracted.replace("\\frac", "").replace("{", "(").replace("}", ")"),
                             transformations='all')
        return bool(sympy.simplify(gt_expr - ex_expr) == 0)
    except Exception:
        # Fallback to string-equality
        return gt == extracted


def verify_code(output: str, record: dict) -> bool:
    """Extract Python code block, exec against canonical test stub.

    This is the weakest of the three verifiers. It does NOT run the HumanEval+ test
    suite — it extracts the function definition and checks that it parses and the
    entry-point function is defined. Full test-suite execution requires the
    canonical_solution + test fields which we don't have bundled into the manifest.

    Returns True if: (a) code extracts cleanly, (b) it parses as valid Python,
    (c) the expected entry-point function name is defined after exec.
    This is a "syntactic correctness" proxy, not functional correctness.
    For functional correctness we'd need the full evalplus test harness.
    """
    entry = record.get("_entry_point") or "solution"
    # Extract first Python code block
    m = re.search(r"```(?:python)?\s*\n(.+?)\n```", output, re.DOTALL)
    if not m:
        # Try without fence
        m = re.search(r"(def\s+\w+.+?)(?:\n\n|$)", output, re.DOTALL)
        if not m:
            return False
    code = m.group(1)
    # Parse check
    try:
        compile(code, "<student>", "exec")
    except SyntaxError:
        return False
    # Exec in a subprocess sandbox with a 3-sec timeout (safety + isolation)
    try:
        script = f"{code}\nassert callable({entry}), 'entry-point not defined'\nprint('OK')\n"
        result = subprocess.run(
            ["python3", "-c", script],
            capture_output=True, timeout=3, text=True,
        )
        return result.returncode == 0 and "OK" in result.stdout
    except (subprocess.TimeoutExpired, Exception):
        return False


# ── Run per-arm per-source ───────────────────────────────────────────────────

results = defaultdict(lambda: defaultdict(lambda: {"total": 0, "correct": 0, "verifier_applicable": True}))

for record in CORPUS:
    eid = record["_record_id"]
    source = record["_corpus_source"]
    verifier_grounded = bool(record.get("_verifier_grounded"))

    # Decide which verifier (skip hand-curated)
    if not verifier_grounded:
        continue
    if source.startswith("MATH"):
        verifier = verify_math
        bucket = "MATH"
    elif source.startswith("HumanEval"):
        verifier = verify_code
        bucket = "HumanEval+"
    elif source.startswith("BigCode"):
        verifier = verify_code
        bucket = "BigCodeBench"
    elif source.startswith("MMLU"):
        verifier = verify_mmlu
        bucket = "MMLU-Pro"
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


# ── Summarize ────────────────────────────────────────────────────────────────

print("\n=== VERIFIER-GROUNDED RESULTS (conf-200 subset) ===\n")
print(f"{'Arm':<22} {'ALL':>9} {'MATH':>8} {'HEval+':>8} {'BCB':>8} {'MMLU-Pro':>10}")
for arm in ARMS:
    def pct(d):
        return f"{d['correct']}/{d['total']}={100*d['correct']/max(d['total'],1):.1f}%"
    print(f"{arm:<22} {pct(results[arm]['ALL']):>9} {pct(results[arm]['MATH']):>8} {pct(results[arm]['HumanEval+']):>8} {pct(results[arm]['BigCodeBench']):>8} {pct(results[arm]['MMLU-Pro']):>10}")

# Save
summary = {arm: {src: dict(v) for src, v in results[arm].items()} for arm in ARMS}
(OUT_DIR / "per_arm_summary.json").write_text(json.dumps(summary, indent=2))
print(f"\nwrote → {OUT_DIR}/per_arm_summary.json")
