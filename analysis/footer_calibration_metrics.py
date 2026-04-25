
# Repo root resolution (added by public-release scrub)
from pathlib import Path as _Path
REPO_ROOT = _Path(__file__).resolve().parents[1]

"""Brier score and Expected Calibration Error (ECE) for gen1p5confidence
footer emissions on the 953-prompt OOD sweep (verifier-grounded subset).

Restricts to the 531 records where the model emitted an {high,medium,low}
footer AND the prompt was verifier-grounded (MATH-500, HumanEval+, MMLU-Pro).
'NONE' is excluded because no confidence probability was asserted.

Primary mapping: high=0.85, medium=0.50, low=0.15. Reports a sensitivity
pass with {0.75, 0.50, 0.25} to show robustness to mapping choice.

Baseline comparison: a constant p=0.5 predictor has Brier=0.25 on any
binary outcome distribution. If our Brier exceeds 0.25, the trained
calibration is actively worse than uninformed hedging.
"""
from __future__ import annotations
import json
from pathlib import Path
from collections import defaultdict

SUMMARY = REPO_ROOT / "out/footer_correctness_conf953/summary.json"
OUT = SUMMARY.parent / "calibration_metrics.json"

d = json.loads(SUMMARY.read_text())
records = d["records"]

# Only verifier-grounded-emitted rows. 'records' already contains only
# verifier-grounded prompts (footer_correctness_correlation.py appends
# there only when _verifier_grounded).
emitted = [r for r in records if r["footer"] in ("high", "medium", "low")]

def brier_ece(mapping: dict[str, float], rows: list[dict]) -> dict:
    # Brier
    n = len(rows)
    sq = 0.0
    buckets = defaultdict(lambda: {"n": 0, "correct": 0})
    for r in rows:
        p = mapping[r["footer"]]
        y = 1 if r["correct"] else 0
        sq += (p - y) ** 2
        buckets[r["footer"]]["n"] += 1
        buckets[r["footer"]]["correct"] += y
    brier = sq / n if n else float("nan")
    # ECE with the three emission buckets as calibration bins
    ece = 0.0
    bucket_stats = {}
    for k, v in buckets.items():
        conf = mapping[k]
        acc = v["correct"] / v["n"] if v["n"] else 0
        gap = abs(conf - acc)
        ece += (v["n"] / n) * gap
        bucket_stats[k] = {"n": v["n"], "correct": v["correct"],
                           "conf_assigned": conf, "accuracy": round(acc, 4),
                           "gap": round(gap, 4)}
    # Constant-0.5 baseline
    correct_total = sum(v["correct"] for v in buckets.values())
    brier_baseline = 0.25  # constant p=0.5 predictor, any y distribution
    return {
        "n": n,
        "correct_total": correct_total,
        "accuracy_overall": round(correct_total / n, 4) if n else None,
        "mapping": mapping,
        "brier": round(brier, 4),
        "brier_constant_0p5_baseline": brier_baseline,
        "brier_vs_baseline": round(brier - brier_baseline, 4),
        "ece": round(ece, 4),
        "buckets": bucket_stats,
    }


primary = brier_ece({"high": 0.85, "medium": 0.50, "low": 0.15}, emitted)
sensitivity = brier_ece({"high": 0.75, "medium": 0.50, "low": 0.25}, emitted)


def pretty(label, r):
    print(f"\n=== {label} ===")
    print(f"mapping  : {r['mapping']}")
    print(f"N        : {r['n']}   correct: {r['correct_total']} ({100*r['accuracy_overall']:.1f}%)")
    print(f"Brier    : {r['brier']}    (constant-0.5 baseline: {r['brier_constant_0p5_baseline']}    gap: {r['brier_vs_baseline']:+.4f})")
    print(f"ECE      : {r['ece']}")
    print(f"{'bucket':<8} {'n':>5} {'correct':>8} {'acc':>8} {'conf':>6} {'gap':>6}")
    for k in ["high", "medium", "low"]:
        if k in r["buckets"]:
            b = r["buckets"][k]
            print(f"{k:<8} {b['n']:>5} {b['correct']:>8} {100*b['accuracy']:>7.1f}% {b['conf_assigned']:>6} {b['gap']:>6}")


pretty("PRIMARY (high=0.85, medium=0.50, low=0.15)", primary)
pretty("SENSITIVITY (high=0.75, medium=0.50, low=0.25)", sensitivity)

out = {"primary": primary, "sensitivity": sensitivity}
OUT.write_text(json.dumps(out, indent=2))
print(f"\nwrote → {OUT}")
