# Human-Baseline Evaluator Instructions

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

- Spearman $\rho$ between your 50-prompt Borda ranking and the 4-judge LLM Borda ranking (per-prompt)
- Agreement rate between your top-1 pick and the 4-judge majority top-1
- Agreement rate between your top-1 pick and the deterministic verifier's correct arm (where verifier-grounded)
- Commentary on the prompts where you, the LLM panel, and the verifier disagree

Your individual rankings will not be published without your consent.
