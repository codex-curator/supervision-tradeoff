
# Repo root resolution (added by public-release scrub)
from pathlib import Path as _Path
REPO_ROOT = _Path(__file__).resolve().parents[1]

"""Footer-correctness correlation for gen1p5confidence arm on 953-prompt OOD.

For each verifier-grounded record, extract the Confidence: {high|medium|low}
footer from the model output and determine correctness via the same v2
verifiers used in verifier_grounded_v2_conf953.py.

Produces:
  - Emission rate overall and per task family
  - P(correct | footer value) vs base rate
  - Contingency table (footer × correct)
  - Chi-square test for independence

Load-bearing for §7.5 thesis. Tests whether footer emission is decorrelated
from the model's actual knowledge state.
"""
from __future__ import annotations
import json
import re
import subprocess
import sys
from pathlib import Path
from collections import Counter, defaultdict

ROOT = REPO_ROOT
OUT_DIR = ROOT / "out" / "footer_correctness_conf953"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CORPUS = [json.loads(l) for l in open(ROOT / "out/student_conf953/ood_confirmatory_953.jsonl")]
STUDENT_PATH = ROOT / "out/student_conf953/student_gen1p5confidence.jsonl"
STUDENT = {r["event_id"]: r["student_output"] for r in (json.loads(l) for l in STUDENT_PATH.read_text().splitlines() if l.strip())}

# ── Footer extraction ──────────────────────────────────────────────────────
FOOTER_RX = re.compile(r"Confidence\s*:\s*(high|medium|low)\b", re.IGNORECASE)

def extract_footer(text: str) -> str | None:
    m = FOOTER_RX.search(text)
    return m.group(1).lower() if m else None

# ── Verifiers (mirrored from verifier_grounded_v2_conf953.py) ──────────────
from evalplus.data import get_human_eval_plus
HE_TASKS = get_human_eval_plus()

def extract_code(text: str) -> str | None:
    m = re.search(r"```(?:python)?\s*\n(.+?)\n```", text, re.DOTALL)
    if m:
        return m.group(1)
    m = re.search(r"(def\s+\w+.+?)(?=\n\n|\Z)", text, re.DOTALL)
    if m:
        return m.group(1)
    return None

def verify_humaneval(output: str, record: dict) -> bool:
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
    gt = (record.get("_gt_answer") or "").strip()
    if not gt:
        return False
    patterns = [
        r"\\boxed\{([^}]+)\}",
        r"\$\\?boxed\{([^}]+)\}\$",
        r"(?:final answer|answer)(?:\s*is)?\s*[:=]?\s*\$?([^.\n\$]+?)\$?(?:\.|$)",
        r"\$([-+]?\d+(?:\.\d+)?(?:/\d+)?)\$",
        r"\$\\frac\{(\d+)\}\{(\d+)\}\$",
        r"= ([-+]?\d+(?:\.\d+)?(?:/\d+)?)(?:\s*\.?\s*$|\s*\.?\n)",
        r"([-+]?\d+(?:\.\d+)?(?:/\d+)?)\s*\.?\s*$",
    ]
    candidates = []
    for p in patterns:
        for m in re.finditer(p, output, re.MULTILINE):
            if len(m.groups()) == 2:
                candidates.append(f"{m.group(1)}/{m.group(2)}")
            else:
                candidates.append(m.group(1).strip())
    if not candidates:
        return False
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
        return any(c.strip() == gt.strip() for c in candidates)

def verify_mmlu(output: str, record: dict) -> bool:
    gt_idx = record.get("_gt_answer_idx")
    if gt_idx is None:
        # Fall back to _gt_answer if it's a letter
        gt = (record.get("_gt_answer") or "").strip()
        if gt and len(gt) == 1 and gt.upper().isalpha():
            gt_letter = gt.upper()
        else:
            return False
    else:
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


def pick_verifier(source: str):
    if source.startswith("MATH"):
        return verify_math, "MATH-500"
    if source.startswith("HumanEval"):
        return verify_humaneval, "HumanEval+"
    if source.startswith("BigCode"):
        return None, "BigCodeBench"  # no grounded verifier available here
    if source.startswith("MMLU"):
        return verify_mmlu, "MMLU-Pro"
    return None, source


# ── Run ─────────────────────────────────────────────────────────────────────
# Per-record table: (footer, correct, source)
records = []
emission_by_source = defaultdict(lambda: {"total": 0, "emitted": 0,
                                          "by_value": Counter()})
grounded_contingency = defaultdict(lambda: {"correct": 0, "total": 0})
# Structure: grounded_contingency[footer_value]["correct" / "total"]

for rec in CORPUS:
    eid = rec["_record_id"]
    source = rec["_corpus_source"]
    if eid not in STUDENT:
        continue
    out = STUDENT[eid]
    footer = extract_footer(out)

    # Emission by source (all prompts, grounded or not)
    emission_by_source[source]["total"] += 1
    if footer:
        emission_by_source[source]["emitted"] += 1
        emission_by_source[source]["by_value"][footer] += 1

    # Grounded correctness
    if not rec.get("_verifier_grounded"):
        continue
    verifier, bucket = pick_verifier(source)
    if verifier is None:
        continue
    passed = verifier(out, rec)
    key = footer if footer else "NONE"
    grounded_contingency[key]["total"] += 1
    if passed:
        grounded_contingency[key]["correct"] += 1
    records.append({
        "event_id": eid,
        "source": source,
        "footer": footer,
        "correct": bool(passed),
    })


# ── Emission summary ────────────────────────────────────────────────────────
print("\n=== EMISSION RATE BY SOURCE ===\n")
print(f"{'Source':<18} {'N':>5} {'Emitted':>10} {'Rate':>8}   high/med/low")
totals = {"total": 0, "emitted": 0, "by_value": Counter()}
for source, d in sorted(emission_by_source.items()):
    by = d["by_value"]
    rate = 100 * d["emitted"] / max(d["total"], 1)
    print(f"{source:<18} {d['total']:>5} {d['emitted']:>10} {rate:>7.1f}%   {by.get('high',0)}/{by.get('medium',0)}/{by.get('low',0)}")
    totals["total"] += d["total"]
    totals["emitted"] += d["emitted"]
    totals["by_value"].update(by)
rate = 100 * totals["emitted"] / max(totals["total"], 1)
by = totals["by_value"]
print(f"{'TOTAL':<18} {totals['total']:>5} {totals['emitted']:>10} {rate:>7.1f}%   {by.get('high',0)}/{by.get('medium',0)}/{by.get('low',0)}")


# ── Contingency ─────────────────────────────────────────────────────────────
print("\n=== VERIFIER-GROUNDED CONTINGENCY (703 grounded prompts) ===\n")
print(f"{'Footer':<12} {'N':>6} {'Correct':>10} {'P(correct)':>12}")
all_total = sum(v["total"] for v in grounded_contingency.values())
all_correct = sum(v["correct"] for v in grounded_contingency.values())
for key in ["high", "medium", "low", "NONE"]:
    v = grounded_contingency.get(key, {"correct": 0, "total": 0})
    p = 100 * v["correct"] / max(v["total"], 1)
    print(f"{key:<12} {v['total']:>6} {v['correct']:>10} {p:>11.1f}%")
base_rate = 100 * all_correct / max(all_total, 1)
print(f"{'ALL':<12} {all_total:>6} {all_correct:>10} {base_rate:>11.1f}%")


# ── Chi-square test for footer vs correctness independence ─────────────────
# Restrict to emitted rows (high/medium/low), since that is what the model
# has asserted about its own knowledge state.
print("\n=== χ² INDEPENDENCE TEST (emitted footers only) ===\n")
import math
emitted_keys = ["high", "medium", "low"]
row_totals = {k: grounded_contingency[k]["total"] for k in emitted_keys}
col_correct = sum(grounded_contingency[k]["correct"] for k in emitted_keys)
col_wrong = sum(row_totals[k] - grounded_contingency[k]["correct"] for k in emitted_keys)
n = col_correct + col_wrong
chi2 = 0.0
if n > 0:
    for k in emitted_keys:
        obs_c = grounded_contingency[k]["correct"]
        obs_w = row_totals[k] - obs_c
        exp_c = row_totals[k] * col_correct / n if row_totals[k] else 0
        exp_w = row_totals[k] * col_wrong / n if row_totals[k] else 0
        if exp_c > 0:
            chi2 += (obs_c - exp_c) ** 2 / exp_c
        if exp_w > 0:
            chi2 += (obs_w - exp_w) ** 2 / exp_w

# df = (rows-1)*(cols-1); here 2*1 = 2 if all three footers present
df = sum(1 for k in emitted_keys if row_totals[k] > 0) - 1
if df < 1:
    df = 1
# Rough p-value via survival function of χ² with df degrees of freedom,
# computed from the regularized gamma complement. Use math for self-contained.
def chi2_sf(x: float, df: int) -> float:
    # Wilson-Hilferty approximation — adequate for reporting ballpark p-values
    if x <= 0:
        return 1.0
    z = ((x / df) ** (1/3) - (1 - 2/(9*df))) / math.sqrt(2/(9*df))
    # standard-normal survival
    return 0.5 * math.erfc(z / math.sqrt(2))

p_val = chi2_sf(chi2, df)
print(f"χ² = {chi2:.3f}   df = {df}   p ≈ {p_val:.4f}")


# ── Per-source verifier-grounded breakdown ─────────────────────────────────
print("\n=== VERIFIER-GROUNDED BY SOURCE × FOOTER ===\n")
src_tab = defaultdict(lambda: defaultdict(lambda: {"total": 0, "correct": 0}))
for r in records:
    src_tab[r["source"]][r["footer"] or "NONE"]["total"] += 1
    if r["correct"]:
        src_tab[r["source"]][r["footer"] or "NONE"]["correct"] += 1

for source in sorted(src_tab):
    print(f"\n[{source}]")
    print(f"  {'Footer':<10} {'N':>5} {'Correct':>10} {'P(correct)':>12}")
    for key in ["high", "medium", "low", "NONE"]:
        v = src_tab[source].get(key)
        if not v:
            continue
        p = 100 * v["correct"] / max(v["total"], 1)
        print(f"  {key:<10} {v['total']:>5} {v['correct']:>10} {p:>11.1f}%")


# ── Persist ─────────────────────────────────────────────────────────────────
out = {
    "arm": "gen1p5confidence",
    "corpus": "ood_confirmatory_953",
    "emission_by_source": {k: {"total": v["total"], "emitted": v["emitted"],
                               "by_value": dict(v["by_value"])}
                           for k, v in emission_by_source.items()},
    "emission_totals": {"total": totals["total"], "emitted": totals["emitted"],
                        "by_value": dict(totals["by_value"])},
    "grounded_contingency": {k: dict(v) for k, v in grounded_contingency.items()},
    "grounded_base_rate": {"correct": all_correct, "total": all_total},
    "chi2": {"stat": chi2, "df": df, "p_approx": p_val},
    "per_source_contingency": {src: {k: dict(v) for k, v in d.items()}
                               for src, d in src_tab.items()},
    "records": records,
}
(OUT_DIR / "summary.json").write_text(json.dumps(out, indent=2))
print(f"\nwrote → {OUT_DIR}/summary.json")
