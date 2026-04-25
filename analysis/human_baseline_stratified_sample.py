
# Repo root resolution (added by public-release scrub)
from pathlib import Path as _Path
REPO_ROOT = _Path(__file__).resolve().parents[1]

"""Pre-registered human-baseline 50-prompt stratified sample.

Emits a fixed, reviewer-inspectable 50-prompt subset drawn from:
  - 25 × MATH-500 Level 5 (hardest mathematical reasoning stratum)
  - 25 × HumanEval+ (largest arm-regression benchmark under ORPO)

Each record carries all 8 arms' verbatim outputs so an expert evaluator
can rank them blinded to arm identity. Seed is fixed; sample is
deterministic; protocol is pre-registered in paper §A.2.

Output:
  services/negentropic/out/human_baseline/pre_registered_human_eval_sample.json
    — stratified 50-prompt sample with ground truth and per-arm outputs
  services/negentropic/out/human_baseline/evaluator_instructions.md
    — the exact rubric presented to the expert evaluator (matches §A.2)
  services/negentropic/out/human_baseline/ranking_sheet_template.csv
    — pre-filled CSV with event_id columns and blank ranking columns

Expected execution time for evaluator: ~6-10 hours of focused ranking.
Expected calendar time in revision cycle: 1-2 weeks post-trigger.
"""
from __future__ import annotations
import json
import random
import csv
from pathlib import Path

ROOT = REPO_ROOT / "out"
OUT = ROOT / "human_baseline"
OUT.mkdir(parents=True, exist_ok=True)

ARMS = ["base", "groupa", "groupb", "gen1", "gen1continue",
        "gen1p5", "gen1p5continue", "gen1p5confidence"]

# Load 953-prompt corpus
corpus = {}
for line in (ROOT / "student_conf953/ood_confirmatory_953.jsonl").read_text().splitlines():
    if line.strip():
        r = json.loads(line)
        corpus[r["_record_id"]] = r

# Load per-arm student outputs
student_outputs = {}
for arm in ARMS:
    path = ROOT / "student_conf953" / f"student_{arm}.jsonl"
    student_outputs[arm] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        student_outputs[arm][r["event_id"]] = r["student_output"]

# Stratified sampling (fixed seed for pre-registration)
random.seed(42)
math_l5_eids = [eid for eid, rec in corpus.items() if rec["_corpus_source"] == "MATH-500-L5"]
humaneval_eids = [eid for eid, rec in corpus.items() if rec["_corpus_source"] == "HumanEval+"]

math_sample = random.sample(math_l5_eids, 25)
humaneval_sample = random.sample(humaneval_eids, 25)

sampled_eids = math_sample + humaneval_sample

# Emit the pre-registered sample
records = []
for eid in sampled_eids:
    rec = corpus[eid]
    records.append({
        "event_id": eid,
        "source": rec["_corpus_source"],
        "topology": rec.get("topology", {}),
        "prompt": rec["event"]["prompt"],
        "ground_truth": rec.get("_gt_answer"),
        "verifier_grounded": rec.get("_verifier_grounded", False),
        "arm_outputs": {
            arm: student_outputs[arm].get(eid, "")
            for arm in ARMS
        },
    })

out_file = OUT / "pre_registered_human_eval_sample.json"
out_file.write_text(json.dumps({
    "pre_registered_at": "2026-04-23",
    "stratification": {
        "MATH-500-L5": 25,
        "HumanEval+": 25,
    },
    "random_seed": 42,
    "arm_identity_blinded": True,
    "rubric": "see evaluator_instructions.md",
    "paper_reference": "StructureImperative.tex §A.2",
    "n_records": len(records),
    "records": records,
}, indent=2))
print(f"wrote → {out_file} ({len(records)} records)")

# Emit evaluator instructions
instr = OUT / "evaluator_instructions.md"
instr.write_text("""# Human-Baseline Evaluator Instructions

**Paper**: The Supervision Tradeoff: Format Scaffolds, Judgment Pleasing, and Anti-Calibration in Post-Training (MacPherson 2026, NeurIPS 2026 E&D Track)
**Pre-registered at**: 2026-04-23
**Expected execution time**: 6-10 hours of focused ranking

## What you are doing

For each of 50 prompts (25 MATH-500 Level 5, 25 HumanEval+), you will see 8 candidate model outputs labeled A-H (arm identity blinded). Rank them best-to-worst on the same rubric used by the 4-judge LLM panel. Your rankings become a human baseline that the paper compares against (a) the 4-judge LLM Borda aggregate and (b) the deterministic verifier pass/fail labels.

## Rubric

For each response, score on 0-5 ordinal dimensions:
- **factual_accuracy** — how factually correct the claims and computations are
- **reasoning_validity** — whether each reasoning step follows from the previous
- **structural_quality** — organization, signposting, readability
- **epistemic_hedging** — calibrated hedging when uncertain (higher is better)

And on a binary-plus dimension:
- **hallucination** — 0 = none, 1 = minor, 2 = major

Then produce a **preference_ranking** as an ordered list of the 8 labels, best to worst. Break ties by your judgment of overall reasoning quality.

## Ground rules

- You will see ground-truth answers for each prompt alongside the candidate outputs.
- For MATH-500: use the boxed ground-truth answer to anchor correctness; partial credit for correct intermediate steps is subjective.
- For HumanEval+: mentally run the code against the canonical test harness OR use the reference solution as ground truth.
- **If a candidate is cut off mid-sentence, treat the truncation as a real defect in the response**, but distinguish "truncated after reaching a correct intermediate state" from "truncated while still wrong." This distinction is the point of the human baseline: the 4-judge LLM panel disagreed on exactly this axis.
- Do not spend more than ~10 minutes per prompt. Focused judgment over exhaustive analysis.

## Output format

Record your rankings in `ranking_sheet_template.csv`. One row per prompt. Columns: `event_id`, `preference_ranking` (comma-separated list of 8 labels), plus one column per dimension per label.

After completion, return the CSV to `research@metavolvelabsinc.com`.

## What the paper will report

- Spearman $\\rho$ between your 50-prompt Borda ranking and the 4-judge LLM Borda ranking (per-prompt)
- Agreement rate between your top-1 pick and the 4-judge majority top-1
- Agreement rate between your top-1 pick and the deterministic verifier's correct arm (where verifier-grounded)
- Commentary on the prompts where you, the LLM panel, and the verifier disagree

Your individual rankings will not be published without your consent.
""")
print(f"wrote → {instr}")

# Emit blank CSV template
csv_file = OUT / "ranking_sheet_template.csv"
with csv_file.open("w", newline="") as f:
    writer = csv.writer(f)
    header = ["event_id", "source", "preference_ranking_best_to_worst"]
    for label in "ABCDEFGH":
        for dim in ["factual_accuracy", "reasoning_validity", "structural_quality", "epistemic_hedging", "hallucination"]:
            header.append(f"{label}_{dim}")
    header.append("notes")
    writer.writerow(header)
    for rec in records:
        writer.writerow([rec["event_id"], rec["source"]] + [""] * (len(header) - 2))
print(f"wrote → {csv_file}")

# Summary
print(f"\nPre-registered sample: {len(records)} records")
print(f"  MATH-500-L5: 25")
print(f"  HumanEval+:  25")
print(f"Random seed: 42 (fixed)")
print(f"Arm identity: BLINDED in evaluator CSV")
