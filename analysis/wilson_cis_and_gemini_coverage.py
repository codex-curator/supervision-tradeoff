
# Repo root resolution (added by public-release scrub)
from pathlib import Path as _Path
REPO_ROOT = _Path(__file__).resolve().parents[1]

"""Wilson 95% CIs for main paper proportions + Gemini coverage analysis.

Round 1 red-team fix: provide Wilson intervals on every proportion in the
verifier and Borda tables, plus characterize the 77 prompts Gemini did not
judge (91.9% coverage).
"""
from __future__ import annotations
import json
import math
from pathlib import Path
from collections import Counter, defaultdict

ROOT = REPO_ROOT / "out"
OUT = ROOT / "wilson_cis_conf953.json"


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Wilson score 95% CI for proportion k/n. Returns (p_hat, lo, hi)."""
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round(100 * p, 1), round(100 * (center - half), 1), round(100 * (center + half), 1))


def wilson_diff(k1: int, n1: int, k2: int, n2: int, z: float = 1.96) -> tuple[float, float, float]:
    """Approximate 95% CI on p1 - p2 using Normal approximation (adequate at these N).
    Returns (delta_pp, lo_pp, hi_pp)."""
    p1, p2 = k1 / n1, k2 / n2
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    delta = p1 - p2
    return (round(100 * delta, 2), round(100 * (delta - z * se), 2), round(100 * (delta + z * se), 2))


# ── Verifier-grounded proportions (from final_aggregate_conf953.json) ───────
verifier = json.loads((ROOT / "final_aggregate_conf953.json").read_text())["verifier"]

print("=" * 78)
print("WILSON 95% CIs — VERIFIER-GROUNDED PASS RATES (N=703)")
print("=" * 78)
print(f"{'Arm':<30} {'k':>4} {'n':>4} {'p':>6} {'Lo':>6} {'Hi':>6}")
single_cis = {}
for arm, data in verifier.items():
    k = data["ALL"]["correct"]
    n = data["ALL"]["total"]
    p, lo, hi = wilson_ci(k, n)
    single_cis[arm] = {"k": k, "n": n, "p_pct": p, "ci95_lo_pct": lo, "ci95_hi_pct": hi}
    print(f"{arm:<30} {k:>4} {n:>4} {p:>5.1f}% {lo:>5.1f}% {hi:>5.1f}%")

# ── Difference CIs — the fp16-matched linchpin comparisons ─────────────────
print()
print("=" * 78)
print("DIFFERENCE 95% CIs — LOAD-BEARING COMPARISONS")
print("=" * 78)
comparisons = [
    ("Gen-1-continue (fp16) vs Base", "gen1continue", "base"),
    ("Gen-1-continue (fp16) vs Gen-1.5-continue-ORPO (fp16, FP16-MATCHED)", "gen1continue", "gen1p5continue"),
    ("Base vs Gen-1.5-ORPO (4-bit confounded)", "base", "gen1p5"),
    ("Base vs Gen-1.5-continue-ORPO (fp16)", "base", "gen1p5continue"),
    ("Base vs Gen-1.5-Confidence-ORPO (surface, 4-bit)", "base", "gen1p5confidence"),
]
diff_cis = {}
for label, a, b in comparisons:
    d, lo, hi = wilson_diff(
        verifier[a]["ALL"]["correct"], verifier[a]["ALL"]["total"],
        verifier[b]["ALL"]["correct"], verifier[b]["ALL"]["total"],
    )
    crosses_zero = (lo < 0 and hi > 0)
    marker = "CI CROSSES ZERO" if crosses_zero else ""
    print(f"{label:<62}  Δ={d:>+5.2f}pp  [{lo:>+5.2f}, {hi:>+5.2f}]  {marker}")
    diff_cis[label] = {"delta_pp": d, "ci95_lo_pp": lo, "ci95_hi_pp": hi, "crosses_zero": crosses_zero}

# ── Anti-calibration: footer-correctness per bucket (N=97, 419, 15) ────────
print()
print("=" * 78)
print("WILSON 95% CIs — FOOTER-CORRECTNESS (Gen-1.5-Confidence-ORPO)")
print("=" * 78)
footer = json.loads((ROOT / "footer_correctness_conf953/summary.json").read_text())
bucket_cis = {}
for k in ["high", "medium", "low", "NONE"]:
    b = footer["grounded_contingency"].get(k, {})
    if not b:
        continue
    ci = wilson_ci(b["correct"], b["total"])
    bucket_cis[k] = {"k": b["correct"], "n": b["total"], "p_pct": ci[0],
                     "ci95_lo_pct": ci[1], "ci95_hi_pct": ci[2]}
    print(f"P(correct | {k:<6})   {b['correct']:>3}/{b['total']:>3}   "
          f"{ci[0]:>5.1f}%   [{ci[1]:>5.1f}%, {ci[2]:>5.1f}%]")

# Difference: P(correct | high) vs P(correct | medium)
gc = footer["grounded_contingency"]
d, lo, hi = wilson_diff(gc["high"]["correct"], gc["high"]["total"],
                        gc["medium"]["correct"], gc["medium"]["total"])
crosses = (lo < 0 and hi > 0)
print(f"\nΔ P(correct | high) − P(correct | medium)  =  {d:+.2f}pp   [{lo:+.2f}, {hi:+.2f}]   "
      f"{'CI CROSSES ZERO — not distinguishable' if crosses else ''}")
bucket_diff = {"delta_pp": d, "ci95_lo_pp": lo, "ci95_hi_pp": hi, "crosses_zero": crosses}

# ── Gemini-coverage analysis — which 77 prompts did Gemini miss? ──────────
print()
print("=" * 78)
print("GEMINI COVERAGE ANALYSIS")
print("=" * 78)

def load_eids(judge_dir: str) -> set:
    return {p.stem for p in (ROOT / judge_dir).glob("*.json")}

claude_eids = load_eids("judge_8arm_conf953")
gemini_eids = load_eids("judge_8arm_conf953_gemini")
gpt_eids = load_eids("judge_8arm_conf953_gpt")
grok_eids = load_eids("judge_8arm_conf953_grok")

# All events covered by at least one non-Gemini judge
universe = claude_eids | gpt_eids | grok_eids
gemini_missing = universe - gemini_eids
print(f"Universe (Claude ∪ GPT ∪ Grok coverage): {len(universe)}")
print(f"Gemini coverage:                         {len(gemini_eids)}")
print(f"Missing from Gemini:                     {len(gemini_missing)}")

# Distribute the missing prompts across corpus sources
corpus_path = ROOT / "student_conf953/ood_confirmatory_953.jsonl"
source_by_eid = {}
gt_by_eid = {}
for line in corpus_path.read_text().splitlines():
    if not line.strip():
        continue
    r = json.loads(line)
    source_by_eid[r["_record_id"]] = r["_corpus_source"]
    gt_by_eid[r["_record_id"]] = r.get("_verifier_grounded", False)

missing_by_source = Counter(source_by_eid.get(eid, "UNKNOWN") for eid in gemini_missing)
covered_by_source = Counter(source_by_eid[eid] for eid in gemini_eids if eid in source_by_eid)
total_by_source = Counter(source_by_eid.values())

print(f"\n{'Source':<32} {'Total':>7} {'Gemini cov':>11} {'Missing':>9} {'Cov %':>7}")
for source in sorted(total_by_source, key=lambda s: -total_by_source[s]):
    tot = total_by_source[source]
    miss = missing_by_source.get(source, 0)
    cov = covered_by_source.get(source, 0)
    pct = 100 * cov / tot if tot else 0
    print(f"{source:<32} {tot:>7} {cov:>11} {miss:>9} {pct:>6.1f}%")

# Check whether missing is biased toward verifier-grounded or hand-curated
missing_grounded = sum(1 for eid in gemini_missing if gt_by_eid.get(eid, False))
missing_not_grounded = len(gemini_missing) - missing_grounded
total_grounded = sum(1 for v in gt_by_eid.values() if v)
total_not_grounded = len(gt_by_eid) - total_grounded
print(f"\nMissing, verifier-grounded:     {missing_grounded} / {total_grounded} "
      f"({100*missing_grounded/max(total_grounded,1):.1f}%)")
print(f"Missing, non-verifier-grounded: {missing_not_grounded} / {total_not_grounded} "
      f"({100*missing_not_grounded/max(total_not_grounded,1):.1f}%)")

# ── Persist ────────────────────────────────────────────────────────────────
out = {
    "single_proportion_cis_verifier_all": single_cis,
    "difference_cis": diff_cis,
    "footer_bucket_cis": bucket_cis,
    "footer_high_minus_medium_ci": bucket_diff,
    "gemini_coverage": {
        "universe_n": len(universe),
        "gemini_covered_n": len(gemini_eids),
        "gemini_missing_n": len(gemini_missing),
        "missing_by_source": dict(missing_by_source),
        "coverage_by_source": {s: {"total": total_by_source[s],
                                    "covered": covered_by_source.get(s, 0),
                                    "missing": missing_by_source.get(s, 0),
                                    "coverage_pct": round(100*covered_by_source.get(s,0)/total_by_source[s], 1)}
                                for s in total_by_source},
        "missing_grounded": missing_grounded,
        "missing_not_grounded": missing_not_grounded,
    },
}
OUT.write_text(json.dumps(out, indent=2))
print(f"\nwrote → {OUT}")
