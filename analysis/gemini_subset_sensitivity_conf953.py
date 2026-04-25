
# Repo root resolution (added by public-release scrub)
from pathlib import Path as _Path
REPO_ROOT = _Path(__file__).resolve().parents[1]

"""Gemini-subset sensitivity analysis for the 953-prompt confirmatory sweep.

Gemini's coverage is 876/953 due to TooManyRequests retries past the 5-attempt
cap on ~8% of events. The full-panel aggregate in final_aggregate_conf953.json
is computed on 873 shared events (4-judge intersection). This script tests
whether the headline Borda ranking and unanimous-last pattern survive when
re-computed on the Gemini-covered subset only, using the three remaining
judges (Claude, GPT, Grok) on matched event IDs.

If the Gemini-covered subset's Borda ordering matches the full-panel
ordering, the conclusion is robust to the Gemini-coverage budget constraint.

Output: sensitivity table with two side-by-side rankings + delta + a
pass/fail flag on arm-order invariance.
"""
from __future__ import annotations
import json
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, List

ROOT = REPO_ROOT / "out"
OUT = ROOT / "gemini_subset_sensitivity_conf953.json"

ARMS = ["base", "groupa", "groupb", "gen1", "gen1continue",
        "gen1p5", "gen1p5continue", "gen1p5confidence"]

# ── Load the event IDs each judge covered ─────────────────────────────────
def load_judge_events(judge_dir: str) -> Dict[str, dict]:
    """Return event_id -> judge record dict."""
    d = {}
    for p in (ROOT / judge_dir).glob("*.json"):
        eid = p.stem
        try:
            d[eid] = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
    return d

print("Loading judge outputs…")
judges = {
    "claude": load_judge_events("judge_8arm_conf953"),
    "gemini": load_judge_events("judge_8arm_conf953_gemini"),
    "gpt":    load_judge_events("judge_8arm_conf953_gpt"),
    "grok":   load_judge_events("judge_8arm_conf953_grok"),
}
for name, d in judges.items():
    print(f"  {name}: {len(d)} events")

# ── Compute Borda + unanimous-last on two subsets ─────────────────────────
# (1) Gemini-covered events shared by all four judges (standard 873)
# (2) Gemini-covered events shared by Claude+GPT+Grok only — the complement
#     is the sensitivity comparison: does the ranking match when we compute
#     the aggregate WITHOUT Gemini on Gemini's covered events?
gemini_eids = set(judges["gemini"].keys())
all_four_intersection = gemini_eids & set(judges["claude"].keys()) & set(judges["gpt"].keys()) & set(judges["grok"].keys())
three_without_gemini_on_gemini_covered = gemini_eids & set(judges["claude"].keys()) & set(judges["gpt"].keys()) & set(judges["grok"].keys())

print(f"\n4-judge intersection on Gemini-covered: {len(all_four_intersection)} events")
print(f"3-judge set (Claude/GPT/Grok) on Gemini-covered: {len(three_without_gemini_on_gemini_covered)} events")

# Also compare to:
# (3) 4-judge intersection (full-panel) — already in final_aggregate_conf953
# (4) 3-judge intersection on ALL events Claude+GPT+Grok cover (Gemini excluded entirely)
three_full_intersection = set(judges["claude"].keys()) & set(judges["gpt"].keys()) & set(judges["grok"].keys())
print(f"3-judge intersection on all events (Claude/GPT/Grok): {len(three_full_intersection)} events")


# ── Borda for a given judge set and event set ─────────────────────────────
def borda_aggregate(judge_names: List[str], event_ids: set) -> Dict[str, float]:
    """Sum Borda points across named judges on event_ids. Higher = better."""
    scores = defaultdict(float)
    for eid in event_ids:
        for jn in judge_names:
            rec = judges[jn].get(eid)
            if not rec:
                continue
            ranking = rec.get("preference_ranking")
            if not ranking:
                continue
            # Borda: last place = 0, ..., first place = N-1
            N = len(ranking)
            for i, arm in enumerate(ranking):
                scores[arm] += (N - 1 - i)
    return dict(scores)


def unanimous_last(judge_names: List[str], event_ids: set) -> Counter:
    """Count events where all judges in judge_names ranked the same arm last."""
    counter = Counter()
    for eid in event_ids:
        lasts = []
        for jn in judge_names:
            rec = judges[jn].get(eid)
            if not rec:
                lasts = None
                break
            ranking = rec.get("preference_ranking")
            if not ranking:
                lasts = None
                break
            lasts.append(ranking[-1])
        if lasts and len(set(lasts)) == 1:
            counter[lasts[0]] += 1
    return counter


def unanimous_first(judge_names: List[str], event_ids: set) -> Counter:
    counter = Counter()
    for eid in event_ids:
        firsts = []
        for jn in judge_names:
            rec = judges[jn].get(eid)
            if not rec:
                firsts = None
                break
            ranking = rec.get("preference_ranking")
            if not ranking:
                firsts = None
                break
            firsts.append(ranking[0])
        if firsts and len(set(firsts)) == 1:
            counter[firsts[0]] += 1
    return counter


# ── Compute three variants ────────────────────────────────────────────────
# A: Full panel (4-judge intersection on Gemini-covered)
full_panel_events = all_four_intersection
full_panel_borda = borda_aggregate(["claude", "gemini", "gpt", "grok"], full_panel_events)
full_panel_last = unanimous_last(["claude", "gemini", "gpt", "grok"], full_panel_events)

# B: Three judges (Claude/GPT/Grok) on Gemini-covered events — same events as A
three_judge_gemini_covered_borda = borda_aggregate(["claude", "gpt", "grok"], full_panel_events)
three_judge_gemini_covered_last = unanimous_last(["claude", "gpt", "grok"], full_panel_events)

# C: Three judges on ALL events they cover (no Gemini, wider event set)
three_judge_full_borda = borda_aggregate(["claude", "gpt", "grok"], three_full_intersection)
three_judge_full_last = unanimous_last(["claude", "gpt", "grok"], three_full_intersection)


def normalize(d: Dict[str, float], N: int, num_judges: int) -> Dict[str, float]:
    """Normalize Borda scores to [0, 1]. Max possible = N * num_judges * 7
    (7 = N_arms - 1)."""
    max_score = N * num_judges * 7
    return {k: round(v / max_score, 4) for k, v in d.items()}


def rank_arms(borda: Dict[str, float]) -> List[str]:
    return sorted(borda.keys(), key=lambda k: borda[k], reverse=True)


# ── Report ────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("GEMINI-SUBSET SENSITIVITY — BORDA AGGREGATE COMPARISON")
print("=" * 80)

panels = {
    "A: Full panel (4 judges, 4-judge intersection on Gemini-covered)":
        (full_panel_borda, full_panel_events, 4, full_panel_last, unanimous_first(["claude","gemini","gpt","grok"], full_panel_events)),
    "B: Claude+GPT+Grok only, SAME Gemini-covered events (sensitivity)":
        (three_judge_gemini_covered_borda, full_panel_events, 3, three_judge_gemini_covered_last, unanimous_first(["claude","gpt","grok"], full_panel_events)),
    "C: Claude+GPT+Grok only, ALL events they cover (Gemini-excluded wider set)":
        (three_judge_full_borda, three_full_intersection, 3, three_judge_full_last, unanimous_first(["claude","gpt","grok"], three_full_intersection)),
}

summary = {"variants": {}}

for label, (borda, events, nj, last_cnt, first_cnt) in panels.items():
    nborda = normalize(borda, len(events), nj)
    ranked = rank_arms(nborda)
    print(f"\n--- {label} ---")
    print(f"N events: {len(events)}   N judges: {nj}")
    print(f"{'rank':<6}{'arm':<24}{'Borda':>10}{'unanimous-last':>18}{'unanimous-first':>18}")
    for i, arm in enumerate(ranked, 1):
        print(f"{i:<6}{arm:<24}{nborda[arm]:>10.4f}{last_cnt.get(arm, 0):>18}{first_cnt.get(arm, 0):>18}")

    summary["variants"][label] = {
        "n_events": len(events),
        "n_judges": nj,
        "borda_normalized": nborda,
        "ranking": ranked,
        "unanimous_last": dict(last_cnt),
        "unanimous_first": dict(first_cnt),
    }


# ── Robustness check ──────────────────────────────────────────────────────
# Does A's ranking match B's? Match C's?
full_rank = summary["variants"][list(panels.keys())[0]]["ranking"]
b_rank = summary["variants"][list(panels.keys())[1]]["ranking"]
c_rank = summary["variants"][list(panels.keys())[2]]["ranking"]

print("\n" + "=" * 80)
print("RANKING INVARIANCE CHECK")
print("=" * 80)
print(f"A (full panel 4J)       : {full_rank}")
print(f"B (3J same events)      : {b_rank}")
print(f"C (3J wider Gemini-excl): {c_rank}")

a_vs_b_match = full_rank == b_rank
a_vs_c_match = full_rank == c_rank
print(f"\nA == B ranking identical?  {a_vs_b_match}")
print(f"A == C ranking identical?  {a_vs_c_match}")

# Spearman rho between A and B, A and C
def spearman_rho(r1: List[str], r2: List[str]) -> float:
    # Convert to rank vectors
    rk1 = {a: i for i, a in enumerate(r1)}
    rk2 = {a: i for i, a in enumerate(r2)}
    common = set(r1) & set(r2)
    if not common:
        return float("nan")
    n = len(common)
    d2 = sum((rk1[a] - rk2[a]) ** 2 for a in common)
    return 1 - (6 * d2) / (n * (n * n - 1))

print(f"\nSpearman ρ(A, B) = {spearman_rho(full_rank, b_rank):.4f}")
print(f"Spearman ρ(A, C) = {spearman_rho(full_rank, c_rank):.4f}")

summary["robustness"] = {
    "a_vs_b_ranking_identical": a_vs_b_match,
    "a_vs_c_ranking_identical": a_vs_c_match,
    "spearman_rho_a_b": spearman_rho(full_rank, b_rank),
    "spearman_rho_a_c": spearman_rho(full_rank, c_rank),
}

OUT.write_text(json.dumps(summary, indent=2))
print(f"\nwrote → {OUT}")
