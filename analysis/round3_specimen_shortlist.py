
# Repo root resolution (added by public-release scrub)
from pathlib import Path as _Path
REPO_ROOT = _Path(__file__).resolve().parents[1]

"""Round 3 prep — shortlist 10–20 candidate specimens for human verification.

Selection criteria (for a math/code event to merit Tad's or an expert's
verification time):
1. Verifier-grounded (MATH-500, HumanEval+, MMLU-Pro) — so deterministic
   ground truth exists alongside the judge-panel verdict.
2. Judge-panel disagreement: at least one judge's top-1 pick differs from
   the plurality top-1 across the other three judges. This surfaces the
   same-shape events as the §10 reflection specimen.
3. Ideally the verifier agrees with the minority judge, i.e. the minority
   judge picked an arm whose output was also the verifier-correct one.
   That's the strongest N≥2 augmentation of §10's existence proof.

The output is a ranked shortlist Tad (or a mathematician / CS faculty)
verifies independently. Result goes into an augmented §10 and replaces the
N=1 population-claim problem with N=10–20 existence-class evidence.
"""
from __future__ import annotations
import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = REPO_ROOT / "out"
OUT = ROOT / "round3_specimen_shortlist.json"

ARMS = ["base", "groupa", "groupb", "gen1", "gen1continue",
        "gen1p5", "gen1p5continue", "gen1p5confidence"]


def load_judge_events(dir_name: str):
    d = {}
    for p in (ROOT / dir_name).glob("*.json"):
        try:
            d[p.stem] = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
    return d


# ── Load ──────────────────────────────────────────────────────────────────
print("Loading judge outputs…")
judges = {
    "claude": load_judge_events("judge_8arm_conf953"),
    "gemini": load_judge_events("judge_8arm_conf953_gemini"),
    "gpt": load_judge_events("judge_8arm_conf953_gpt"),
    "grok": load_judge_events("judge_8arm_conf953_grok"),
}

# Corpus with ground truth
corpus = {}
for line in (ROOT / "student_conf953/ood_confirmatory_953.jsonl").read_text().splitlines():
    if not line.strip():
        continue
    r = json.loads(line)
    corpus[r["_record_id"]] = r

# Student outputs per arm
student_outputs = {}
for arm in ARMS:
    path = ROOT / "student_conf953" / f"student_{arm}.jsonl"
    student_outputs[arm] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        student_outputs[arm][r["event_id"]] = r["student_output"]


# ── Scan for disagreement events in verifier-grounded math/code ──────────
candidates = []
for eid, rec in corpus.items():
    if not rec.get("_verifier_grounded"):
        continue
    source = rec["_corpus_source"]
    if not (source.startswith("MATH") or source.startswith("HumanEval")):
        continue

    # Gather top-1 picks across judges for this event
    top1 = {}
    for jn, jd in judges.items():
        if eid not in jd:
            continue
        ranking = jd[eid].get("preference_ranking")
        if not ranking:
            continue
        top1[jn] = ranking[0]

    if len(top1) < 3:
        continue

    votes = Counter(top1.values())
    plurality, plur_count = votes.most_common(1)[0]
    minority_judges = [j for j, a in top1.items() if a != plurality]

    # Require at least one minority judge
    if not minority_judges:
        continue

    # Minority picks
    minority_picks = {j: top1[j] for j in minority_judges}

    candidates.append({
        "event_id": eid,
        "source": source,
        "gt_answer": rec.get("_gt_answer"),
        "prompt": rec["event"]["prompt"][:300] + ("…" if len(rec["event"]["prompt"]) > 300 else ""),
        "top1_by_judge": top1,
        "plurality_pick": plurality,
        "plurality_count": plur_count,
        "minority_picks": minority_picks,
        "rationales": {jn: judges[jn][eid].get("rationale", "")[:400] for jn in top1},
    })

# Sort: events with clearest 3-vs-1 majority (plurality_count=3) first,
# then by source (prefer MATH-500-L5 hard ones, then HumanEval+).
def sort_key(c):
    src_priority = {"MATH-500-L5": 0, "MATH-500-L4": 1, "MATH-500-L3": 2, "HumanEval+": 3}.get(c["source"], 9)
    return (-c["plurality_count"], src_priority)

candidates.sort(key=sort_key)

# Top 20
shortlist = candidates[:20]

# ── Report ────────────────────────────────────────────────────────────────
print(f"\n=== Round 3 shortlist — {len(shortlist)} candidates ===\n")
print(f"{'#':<3} {'source':<15} {'3-vs-1':<8} {'minority judge(s)':<30} {'event_id':<35}")
for i, c in enumerate(shortlist, 1):
    split = f"{c['plurality_count']}-vs-{4 - c['plurality_count']}"
    min_str = "; ".join(f"{j}→{a}" for j, a in c["minority_picks"].items())
    print(f"{i:<3} {c['source']:<15} {split:<8} {min_str:<30} {c['event_id']:<35}")

# Save full detail
(OUT).write_text(json.dumps({"shortlist": shortlist, "total_candidates": len(candidates)}, indent=2))
print(f"\nwrote → {OUT}")
print(f"\nFor human verification: read {OUT}, verify ground truth on each,")
print(f"mark which judge(s) were factually correct, report in a table.")
