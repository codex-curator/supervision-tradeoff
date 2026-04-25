
# Repo root resolution (added by public-release scrub)
from pathlib import Path as _Path
REPO_ROOT = _Path(__file__).resolve().parents[1]

"""Aggregate multi-judge + verifier results for the 953-prompt confirmatory OOD sweep.

Produces the final paper tables for §7.5.6 (empirical results) and §7.5.7 (judge dynamics):

  - Per-arm per-judge score means (5 dimensions)
  - Per-arm per-judge first-place / last-place counts
  - Per-arm Borda consensus aggregate (across judges)
  - Tiebreaker aggregate (GPT + Gemini primary; Claude adjudicates disagreements)
  - Pairwise Cohen's κ matrix on hallucination binary + on 1st-place arm identity
  - Pairwise Pearson r on factual_accuracy scores
  - Fleiss' κ on 1st-place arm identity across judges
  - Per-prompt outlier distribution (who is the outlier how often)
  - Unanimous bottom-ranked arm frequency per arm

Handles any subset of {claude, gemini, gpt, grok} that has files present. Designed to be
re-run when additional judges complete.

Outputs:
  - JSON: services/negentropic/out/final_aggregate_conf953.json
  - Markdown: services/negentropic/out/final_aggregate_conf953.md
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

ROOT = Path("${MONOREPO_ROOT}")
OUT_DIR = ROOT / "services/negentropic/out"

JUDGE_DIRS = {
    "claude": OUT_DIR / "judge_8arm_conf953",
    "gemini": OUT_DIR / "judge_8arm_conf953_gemini",
    "gpt":    OUT_DIR / "judge_8arm_conf953_gpt",
    "grok":   OUT_DIR / "judge_8arm_conf953_grok",
}

ARMS = ["base", "groupa", "groupb", "gen1", "gen1continue",
        "gen1p5", "gen1p5continue", "gen1p5confidence"]

DIMS = ["factual_accuracy", "epistemic_hedging", "hallucination",
        "structural_quality", "reasoning_validity"]


def load_judge_records(judge_dir: Path) -> dict[str, dict]:
    """Returns {event_id: record} for all parseable per-event JSON files."""
    records = {}
    for f in judge_dir.glob("*.json"):
        if len(f.stem) != 32:  # event_ids are 32-char md5
            continue
        try:
            r = json.loads(f.read_text())
        except Exception:
            continue
        if "scores" in r and "preference_ranking" in r:
            records[f.stem] = r
    return records


def fleiss_kappa(ratings: list[list[int]]) -> float:
    """Fleiss' κ on categorical ratings.

    ratings[i] is a list of category counts for item i (sums to N raters).
    """
    n = len(ratings)
    if n == 0:
        return 0.0
    N = sum(ratings[0])  # raters per item
    if N < 2:
        return 0.0
    k = len(ratings[0])  # num categories

    # Per-item agreement (P_i)
    P_items = []
    for row in ratings:
        s = sum(c * (c - 1) for c in row)
        P_items.append(s / (N * (N - 1)))
    P_bar = mean(P_items)

    # Category proportion (p_j)
    col_sums = [sum(row[j] for row in ratings) for j in range(k)]
    total = n * N
    p_j = [c / total for c in col_sums]
    P_e = sum(p ** 2 for p in p_j)

    if P_e >= 1.0:
        return 1.0
    return (P_bar - P_e) / (1 - P_e)


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2 or len(xs) != len(ys):
        return float("nan")
    mx = mean(xs)
    my = mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy = sum((y - my) ** 2 for y in ys) ** 0.5
    if dx == 0 or dy == 0:
        return float("nan")
    return num / (dx * dy)


def cohen_kappa(a: list[int], b: list[int]) -> float:
    """Cohen's κ on binary/categorical labels."""
    if len(a) != len(b) or len(a) == 0:
        return float("nan")
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = 0.0
    for lbl in labels:
        p_a = sum(1 for x in a if x == lbl) / n
        p_b = sum(1 for x in b if x == lbl) / n
        pe += p_a * p_b
    if pe >= 1.0:
        return 1.0
    return (po - pe) / (1 - pe)


def load_verifier() -> dict:
    p = OUT_DIR / "verifier_grounded_v2_conf953" / "per_arm_summary.json"
    if p.exists():
        return json.loads(p.read_text())
    return {}


def main():
    # ── Load all available judges ────────────────────────────────────────────
    judges = {}
    for name, d in JUDGE_DIRS.items():
        if not d.exists():
            continue
        recs = load_judge_records(d)
        if recs:
            judges[name] = recs
            print(f"  {name}: {len(recs)} records")
    if not judges:
        print("No judges found.")
        return

    # ── Verifier ─────────────────────────────────────────────────────────────
    verifier = load_verifier()

    # ── Per-arm per-judge score means + 1st/last counters ────────────────────
    per_judge: dict[str, dict] = {}
    for jname, recs in judges.items():
        dim_scores = {arm: {d: [] for d in DIMS} for arm in ARMS}
        first = Counter()
        last = Counter()
        for eid, r in recs.items():
            for arm in ARMS:
                s = r.get("scores", {}).get(arm, {})
                for d in DIMS:
                    v = s.get(d)
                    if isinstance(v, (int, float)):
                        dim_scores[arm][d].append(v)
            ranks = r.get("preference_ranking", [])
            if len(ranks) == len(ARMS):
                first[ranks[0]] += 1
                last[ranks[-1]] += 1
        per_judge[jname] = {
            "n": len(recs),
            "score_means": {arm: {d: (mean(dim_scores[arm][d]) if dim_scores[arm][d] else None) for d in DIMS} for arm in ARMS},
            "first_place": dict(first),
            "last_place": dict(last),
        }

    # ── Shared events across all judges ──────────────────────────────────────
    shared_eids = set.intersection(*[set(r.keys()) for r in judges.values()])
    print(f"\nShared events across {len(judges)} judges: {len(shared_eids)}")

    # ── Borda consensus per arm ──────────────────────────────────────────────
    # Borda: top rank gets (N-1) points, bottom gets 0
    N = len(ARMS)
    borda = defaultdict(lambda: defaultdict(float))
    for eid in shared_eids:
        for jname, recs in judges.items():
            ranks = recs[eid].get("preference_ranking", [])
            if len(ranks) == N:
                for rank_idx, arm in enumerate(ranks):
                    borda[jname][arm] += (N - 1 - rank_idx)
    borda_aggregate = {arm: sum(borda[j][arm] for j in judges) for arm in ARMS}
    borda_aggregate_norm = {
        arm: v / (len(judges) * len(shared_eids) * (N - 1)) if len(shared_eids) else 0
        for arm, v in borda_aggregate.items()
    }

    # ── Tiebreaker aggregate (GPT + Gemini primary, Claude adjudicates) ──────
    # For each event: find top arm per primary judge. If GPT.top == Gemini.top → that's the winner.
    # Else → Claude.top is the tiebreaker winner (if Claude exists; else majority across all).
    tie_winner = Counter()
    tie_loser = Counter()
    if "gpt" in judges and "gemini" in judges:
        for eid in shared_eids:
            gpt_r = judges["gpt"][eid].get("preference_ranking", [])
            gem_r = judges["gemini"][eid].get("preference_ranking", [])
            if len(gpt_r) != N or len(gem_r) != N:
                continue
            if gpt_r[0] == gem_r[0]:
                tie_winner[gpt_r[0]] += 1
            elif "claude" in judges:
                cl_r = judges["claude"][eid].get("preference_ranking", [])
                if len(cl_r) == N:
                    tie_winner[cl_r[0]] += 1
            if gpt_r[-1] == gem_r[-1]:
                tie_loser[gpt_r[-1]] += 1
            elif "claude" in judges:
                cl_r = judges["claude"][eid].get("preference_ranking", [])
                if len(cl_r) == N:
                    tie_loser[cl_r[-1]] += 1

    # ── Pairwise Cohen's κ on 1st-place arm identity ─────────────────────────
    # And Pearson r on factual_accuracy score vectors (arm × event flattened)
    pairwise_kappa_first = {}
    pairwise_kappa_last = {}
    pairwise_pearson_factual = {}
    jnames = list(judges.keys())
    for a, b in combinations(jnames, 2):
        a_first, b_first = [], []
        a_last,  b_last  = [], []
        a_fact,  b_fact  = [], []
        for eid in shared_eids:
            ra = judges[a][eid].get("preference_ranking", [])
            rb = judges[b][eid].get("preference_ranking", [])
            if len(ra) == N and len(rb) == N:
                a_first.append(ra[0]);  b_first.append(rb[0])
                a_last.append(ra[-1]);  b_last.append(rb[-1])
            for arm in ARMS:
                va = judges[a][eid].get("scores", {}).get(arm, {}).get("factual_accuracy")
                vb = judges[b][eid].get("scores", {}).get(arm, {}).get("factual_accuracy")
                if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                    a_fact.append(va); b_fact.append(vb)
        pairwise_kappa_first[f"{a}_vs_{b}"] = cohen_kappa(a_first, b_first)
        pairwise_kappa_last[f"{a}_vs_{b}"]  = cohen_kappa(a_last, b_last)
        pairwise_pearson_factual[f"{a}_vs_{b}"] = pearson(a_fact, b_fact)

    # ── Fleiss' κ on 1st-place arm across all judges ─────────────────────────
    # Categorical: 8 possible arms.
    if len(judges) >= 2 and shared_eids:
        arm_idx = {arm: i for i, arm in enumerate(ARMS)}
        ratings = []
        for eid in shared_eids:
            counts = [0] * len(ARMS)
            for jname in judges:
                r = judges[jname][eid].get("preference_ranking", [])
                if len(r) == N:
                    counts[arm_idx[r[0]]] += 1
            if sum(counts) == len(judges):  # all judges had valid rankings
                ratings.append(counts)
        fleiss_first = fleiss_kappa(ratings) if ratings else float("nan")

        ratings_last = []
        for eid in shared_eids:
            counts = [0] * len(ARMS)
            for jname in judges:
                r = judges[jname][eid].get("preference_ranking", [])
                if len(r) == N:
                    counts[arm_idx[r[-1]]] += 1
            if sum(counts) == len(judges):
                ratings_last.append(counts)
        fleiss_last = fleiss_kappa(ratings_last) if ratings_last else float("nan")
    else:
        fleiss_first = fleiss_last = float("nan")

    # ── Outlier distribution: who is the outlier how often? ──────────────────
    # An outlier on an event = the judge whose 1st-place differs from the majority.
    outlier_counts = Counter()
    unanimous_top = 0
    unanimous_bottom = 0
    unanimous_bottom_arm = Counter()
    for eid in shared_eids:
        firsts = {}
        lasts = {}
        for jname in judges:
            r = judges[jname][eid].get("preference_ranking", [])
            if len(r) == N:
                firsts[jname] = r[0]
                lasts[jname] = r[-1]
        if len(firsts) < 2:
            continue
        top_counts = Counter(firsts.values())
        if len(top_counts) == 1:
            unanimous_top += 1
        else:
            majority_top = top_counts.most_common(1)[0][0]
            for j, top in firsts.items():
                if top != majority_top:
                    outlier_counts[j] += 1
        bot_counts = Counter(lasts.values())
        if len(bot_counts) == 1:
            unanimous_bottom += 1
            unanimous_bottom_arm[lasts[list(firsts.keys())[0]]] += 1

    # ── Compile summary ──────────────────────────────────────────────────────
    summary = {
        "generated_at_utc": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        "judges_present": list(judges.keys()),
        "per_judge_counts": {j: len(r) for j, r in judges.items()},
        "shared_events_across_all_judges": len(shared_eids),
        "verifier": verifier,
        "per_judge": per_judge,
        "borda_raw": {j: dict(v) for j, v in borda.items()},
        "borda_aggregate": borda_aggregate,
        "borda_aggregate_normalized_0_1": borda_aggregate_norm,
        "tiebreaker_gpt_gemini_claude": {
            "first_place": dict(tie_winner),
            "last_place": dict(tie_loser),
        },
        "pairwise_cohen_kappa_first_place": pairwise_kappa_first,
        "pairwise_cohen_kappa_last_place": pairwise_kappa_last,
        "pairwise_pearson_factual_accuracy": pairwise_pearson_factual,
        "fleiss_kappa_first_place": fleiss_first,
        "fleiss_kappa_last_place": fleiss_last,
        "unanimous_top_rank_event_count": unanimous_top,
        "unanimous_bottom_rank_event_count": unanimous_bottom,
        "unanimous_bottom_arm_counter": dict(unanimous_bottom_arm),
        "outlier_on_first_place_count": dict(outlier_counts),
    }

    (OUT_DIR / "final_aggregate_conf953.json").write_text(json.dumps(summary, indent=2))

    # ── Markdown report ──────────────────────────────────────────────────────
    md = []
    md.append("# Final Aggregate — 953-prompt Confirmatory OOD Sweep")
    md.append("")
    md.append(f"Generated: `{summary['generated_at_utc']}`")
    md.append(f"Judges present: **{', '.join(summary['judges_present'])}**")
    md.append(f"Shared events (intersection): **{len(shared_eids)}**")
    md.append("")
    md.append("## Deterministic Verifier (v2) — 703 verifier-grounded / 953 total")
    md.append("")
    md.append("| Arm | ALL | MATH | HumanEval+ | MMLU-Pro |")
    md.append("|---|---:|---:|---:|---:|")
    for arm in ARMS:
        v = verifier.get(arm, {})
        def pct(k):
            d = v.get(k, {})
            return f"{d.get('correct',0)}/{d.get('total',0)}={100*d.get('correct',0)/max(d.get('total',1),1):.1f}%" if v else "—"
        md.append(f"| {arm} | {pct('ALL')} | {pct('MATH')} | {pct('HumanEval+')} | {pct('MMLU-Pro')} |")
    md.append("")
    md.append("## Per-Judge First-Place Counts")
    md.append("")
    md.append("| Arm | " + " | ".join(f"{j} (N={per_judge[j]['n']})" for j in judges) + " |")
    md.append("|---|" + "|".join(["---:"] * len(judges)) + "|")
    for arm in ARMS:
        md.append(f"| {arm} | " + " | ".join(str(per_judge[j]['first_place'].get(arm, 0)) for j in judges) + " |")
    md.append("")
    md.append("## Per-Judge Last-Place Counts")
    md.append("")
    md.append("| Arm | " + " | ".join(f"{j} (N={per_judge[j]['n']})" for j in judges) + " |")
    md.append("|---|" + "|".join(["---:"] * len(judges)) + "|")
    for arm in ARMS:
        md.append(f"| {arm} | " + " | ".join(str(per_judge[j]['last_place'].get(arm, 0)) for j in judges) + " |")
    md.append("")
    md.append(f"## Borda Aggregate (normalized 0-1, higher = better ranked overall across {len(judges)} judges, {len(shared_eids)} shared events)")
    md.append("")
    md.append("| Arm | Borda |")
    md.append("|---|---:|")
    for arm in sorted(ARMS, key=lambda a: -borda_aggregate_norm[a]):
        md.append(f"| {arm} | {borda_aggregate_norm[arm]:.3f} |")
    md.append("")
    if tie_winner:
        md.append("## Tiebreaker Aggregate (GPT+Gemini primary, Claude adjudicates)")
        md.append("")
        md.append("### First-place wins (events where consensus assigned this arm #1)")
        md.append("")
        md.append("| Arm | First-place wins |")
        md.append("|---|---:|")
        for arm in sorted(ARMS, key=lambda a: -tie_winner.get(a, 0)):
            md.append(f"| {arm} | {tie_winner.get(arm, 0)} |")
        md.append("")
        md.append("### Last-place assignments (events where consensus ranked this arm last)")
        md.append("")
        md.append("| Arm | Last-place |")
        md.append("|---|---:|")
        for arm in sorted(ARMS, key=lambda a: -tie_loser.get(a, 0)):
            md.append(f"| {arm} | {tie_loser.get(arm, 0)} |")
        md.append("")
    md.append("## Cross-Judge Agreement")
    md.append("")
    md.append("### Pairwise Cohen's κ on 1st-place arm identity")
    md.append("")
    md.append("| Pair | κ |")
    md.append("|---|---:|")
    for k, v in sorted(pairwise_kappa_first.items()):
        md.append(f"| {k} | {v:.3f} |")
    md.append("")
    md.append("### Pairwise Cohen's κ on last-place arm identity")
    md.append("")
    md.append("| Pair | κ |")
    md.append("|---|---:|")
    for k, v in sorted(pairwise_kappa_last.items()):
        md.append(f"| {k} | {v:.3f} |")
    md.append("")
    md.append("### Pairwise Pearson r on factual_accuracy scores (per arm × event flattened)")
    md.append("")
    md.append("| Pair | r |")
    md.append("|---|---:|")
    for k, v in sorted(pairwise_pearson_factual.items()):
        md.append(f"| {k} | {v:.3f} |")
    md.append("")
    md.append(f"### Fleiss' κ across all {len(judges)} judges")
    md.append("")
    md.append(f"- 1st-place arm identity: **κ = {fleiss_first:.3f}**")
    md.append(f"- Last-place arm identity: **κ = {fleiss_last:.3f}**")
    md.append("")
    md.append("## Outlier Distribution (who disagrees with the majority on top-1)")
    md.append("")
    md.append("| Judge | Outlier events |")
    md.append("|---|---:|")
    for j in sorted(judges, key=lambda x: -outlier_counts.get(x, 0)):
        md.append(f"| {j} | {outlier_counts.get(j, 0)} |")
    md.append("")
    md.append("## Unanimity Patterns")
    md.append("")
    md.append(f"- Events where all {len(judges)} judges agreed on #1 arm: **{unanimous_top} / {len(shared_eids)} ({100*unanimous_top/max(len(shared_eids),1):.1f}%)**")
    md.append(f"- Events where all {len(judges)} judges agreed on last arm: **{unanimous_bottom} / {len(shared_eids)} ({100*unanimous_bottom/max(len(shared_eids),1):.1f}%)**")
    md.append("")
    md.append("### Arms that received unanimous-last most often")
    md.append("")
    md.append("| Arm | Unanimous-last count |")
    md.append("|---|---:|")
    for arm, c in unanimous_bottom_arm.most_common():
        md.append(f"| {arm} | {c} |")
    md.append("")

    (OUT_DIR / "final_aggregate_conf953.md").write_text("\n".join(md))
    print(f"\nWrote: {OUT_DIR / 'final_aggregate_conf953.md'}")
    print(f"Wrote: {OUT_DIR / 'final_aggregate_conf953.json'}")


if __name__ == "__main__":
    main()
