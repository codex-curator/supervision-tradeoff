# The Supervision Tradeoff — Reproducibility Code and Data

> Reproducibility material for the paper *The Supervision Tradeoff: Format Scaffolds, Judgment Pleasing, and Anti-Calibration in Post-Training* (MacPherson, 2026, NeurIPS 2026 Evaluations & Datasets Track candidate).
>
> **DOI**: [10.5281/zenodo.19748277](https://doi.org/10.5281/zenodo.19748277) · **Concept DOI**: [10.5281/zenodo.19748276](https://doi.org/10.5281/zenodo.19748276) · **License**: code Apache 2.0, data CC BY 4.0, adapter weights Llama Community License

---

## What this paper claims

A vision-language base (Llama 3.2 11B Vision-Instruct) was post-trained under three preference-aware regimes — naive SFT on a structurally-rich corpus, ORPO on structural-signal preference pairs from Reasoning-NEST v2, and ORPO on a surface-signal preference pair (chosen/rejected differ only by an appended `Confidence: {high|medium|low}` footer) — and evaluated jointly by a 703-prompt deterministic verifier (MATH-500, HumanEval+, MMLU-Pro) and a 4-judge cross-lineage frontier panel (Claude Sonnet 4.6, Gemini 3.1 Pro, GPT-5.4, Grok-4-1) on the same 953-prompt out-of-distribution corpus.

Four findings survive replication pressure:

1. **Alignment Tax** — the untrained Base model dominates the 4-judge Borda aggregate (0.651 normalized) above every fine-tuned arm.
2. **Calibration Compulsion / Epistemic Decoys** — surface-signal ORPO anti-calibrates: Brier 0.296 vs empirical-base-rate's 0.204 (skill score −0.451) on N=531 verifier-grounded emitted-footer prompts.
3. **Density Walk-back** — Group A (sparse) and Group B (dense, 11.1× per-record token density) are statistically indistinguishable on OOD verifier-grounded accuracy (32.9% vs 32.9%) and Borda (0.566 vs 0.575).
4. **Replication Crisis (Demonstrated)** — a pre-registered 3-seed replication of the fp16-matched SFT-vs-ORPO contrast inverts sign and crosses zero (paired diff −4.25pp, 95% t-CI [−8.93, +0.44]). Single-seed Gen-1-continue 34.6% does not reproduce (3-seed mean 22.19%, range [20.9, 23.3]). Post-training verifier accuracy on this base exhibits ~11pp seed-to-seed variance on the SFT arm at matched hyperparameters.

The original "SFT uniquely wins the verifier" headline is withdrawn. A §10 meta-evaluation specimen documents a rubric-weighting disagreement among the four judges on a single MATH-500 Level 5 reflection event.

For the full claim structure, methodology, and CIs, see the paper at the DOI above.

---

## Repository layout

```
supervision-tradeoff/
├── README.md                          ← this file
├── CITATION.cff                       ← citable metadata (Zenodo DOI)
├── LICENSE-CODE                       ← Apache 2.0 (scripts)
├── LICENSE-DATA                       ← CC BY 4.0 (corpus / outputs / judgments)
├── NOTICE                             ← attribution + adapter-weight pointers
├── requirements.txt                   ← Python dependencies
│
├── trainer/                           ← 4 training scripts (Gen-1 SFT, Gen-1-continue fp16,
│                                        Gen-1.5 ORPO, Gen-1.5-Confidence surface-signal ORPO)
│                                        + Dockerfile + deploy hooks
├── student-runner/                    ← L4 inference harness (per-arm 953-prompt scoring)
├── agents/densifier/                  ← three-teacher consensus pipeline
│                                        (Gemini primary, GPT secondary, Claude arbitrator)
├── data/                              ← benchmark event generators
├── orchestrator/                      ← circadian / triggers / states harness
├── analysis/                          ← 10 analysis scripts (verifier_grounded_v2,
│                                        footer_correctness_correlation, footer_calibration_metrics,
│                                        gemini_subset_sensitivity, wilson_cis_and_gemini_coverage,
│                                        round3_specimen_shortlist, aggregate_multijudge,
│                                        human_baseline_stratified_sample)
├── judging/                           ← cross-lineage 4-judge harness
├── scripts/                           ← Round 2 seed replication: training orchestrator,
│                                        halved-chunk inference, polling endgame
├── release/                           ← Croissant 1.0 JSON-LD + HF release notes
├── deposit/                           ← Reasoning-NEST v2 Gen-0 100-record pilot bundle
│                                        (license, manifest, schema, JSONL)
└── out/                               ← all paper-grade aggregate outputs
    ├── final_aggregate_conf953.{json,md}              ← Borda, tiebreaker, unanimous-last,
    │                                                    pairwise κ, factual-accuracy Pearson
    ├── verifier_grounded_v2_conf953/per_arm_summary.json
    ├── footer_correctness_conf953/{summary,calibration_metrics}.json
    ├── gemini_subset_sensitivity_conf953.json
    ├── wilson_cis_conf953.json (referenced by analysis scripts)
    ├── truncation_audit_conf953.json
    ├── student_conf953/                               ← 8 arms × 953 student outputs
    │   └── ood_confirmatory_953.jsonl (the corpus)
    ├── judge_8arm_conf953/                            ← Claude judge: 873 raw JSONs
    ├── judge_8arm_conf953_gemini/                     ← Gemini: 877
    ├── judge_8arm_conf953_gpt/                        ← GPT: 954
    ├── judge_8arm_conf953_grok/                       ← Grok: 954
    ├── seed_replication/                              ← Round 2 outputs
    │   ├── seed_variance_summary.json                 ← Table 1 source
    │   ├── verifier_seed_replication.json
    │   ├── intersection_verifier_555.json             ← N=555 intersection contrast
    │   ├── student_final/                             ← 6 concatenated arm JSONLs (953 each)
    │   ├── intersection/                              ← 6 intersection JSONLs (identical N per arm)
    │   └── ENDGAME_DONE
    └── human_baseline/                                ← pre-registered 50-prompt protocol
```

---

## Reproducing the paper's tables

| Paper table | Generated by |
|---|---|
| Table 1 (three-way Tradeoff matrix) | `final_aggregate_conf953.json` + `verifier_grounded_v2_conf953/per_arm_summary.json` |
| Table 2–4 (schema, error classes, training config) | `release/schema.json` + paper inline |
| Table 8 (Verifier with Wilson CIs) | `wilson_cis_conf953.json::single_proportion_cis_verifier_all` |
| Table 9 (Footer correctness) | `footer_correctness_conf953/summary.json` |
| Table 10 (Difference CIs) | `wilson_cis_conf953.json::difference_cis` |
| Table 11 (Brier mapping sensitivity + skill score) | `footer_correctness_conf953/calibration_metrics.json` |
| Table 12 (Borda + unanimous-last) | `final_aggregate_conf953.json::borda_aggregate_normalized_0_1` |
| Table 13 (Pairwise κ + Pearson) | `final_aggregate_conf953.json::pairwise_cohen_kappa_first_place` |
| Round 2 seed replication (§3.3 + §13) | `out/seed_replication/seed_variance_summary.json` + `intersection_verifier_555.json` |

Re-running:

```bash
# 1. Set env vars for any GCS-touching scripts (training/inference re-runs)
export GCP_PROJECT="your-project-id"
export GCS_BUCKET="gs://your-bucket"

# 2. Install dependencies
pip install -r requirements.txt

# 3. Verifier-grounded scoring on existing per-arm student outputs (no GCS needed)
python analysis/verifier_grounded_v2_conf953.py
# writes → out/verifier_grounded_v2_conf953/per_arm_summary.json

# 4. Multi-judge Borda aggregation
python analysis/aggregate_multijudge_conf953.py
# reads judge_8arm_conf953{,_gemini,_gpt,_grok}/, writes final_aggregate_conf953.json

# 5. Footer correctness + calibration metrics
python analysis/footer_correctness_correlation.py
python analysis/footer_calibration_metrics.py
# writes → out/footer_correctness_conf953/

# 6. Wilson CIs + Gemini coverage
python analysis/wilson_cis_and_gemini_coverage.py
# writes → out/wilson_cis_conf953.json
```

For full re-training (Round 2 seed replication on Cloud Run Jobs), see `scripts/round2_seed_replication.sh` and the per-trainer Dockerfiles in `trainer/`.

---

## Adapter weights and corpus

Adapter weights (8 LoRA + Round 2 seed-replicated 6-arm set) are large (>5 GB total) and **not bundled in this repo**. They are released separately on Hugging Face under the Llama Community License:

- `Metavolve-Labs/supervision-tradeoff-adapters` — *(release pending; URL will land in CITATION.cff once published)*

The full Reasoning-NEST v2 corpus (459 admitted records) is similarly released on Hugging Face. The 100-record Gen-0 pilot is bundled here under `deposit/` and at Zenodo DOI [10.5281/zenodo.19640552](https://doi.org/10.5281/zenodo.19640552).

The 953-prompt confirmatory corpus is in `out/student_conf953/ood_confirmatory_953.jsonl`.

---

## Citation

```bibtex
@misc{macpherson2026supervisiontradeoff,
  title  = {The Supervision Tradeoff: Format Scaffolds, Judgment Pleasing, and Anti-Calibration in Post-Training},
  author = {MacPherson, Tad},
  year   = {2026},
  doi    = {10.5281/zenodo.19748277},
  url    = {https://doi.org/10.5281/zenodo.19748277},
  note   = {Metavolve Labs}
}
```

ORCID: [0009-0002-8659-7479](https://orcid.org/0009-0002-8659-7479) · Contact: `research@metavolvelabsinc.com`

---

## Related work

- **The Density Imperative** (precedent thesis): [10.5281/zenodo.18667735](https://doi.org/10.5281/zenodo.18667735)
- **Cognitive Nutrition** (companion methodology paper): [10.5281/zenodo.18667742](https://doi.org/10.5281/zenodo.18667742)
- **Reasoning-NEST v2 — Gen-0 Pilot Corpus**: [10.5281/zenodo.19640552](https://doi.org/10.5281/zenodo.19640552)

---

## Notes on this release

This repository is a focused public extract of the paper's reproducibility code and data. The full development monorepo includes additional infrastructure (websites, agents for unrelated business workflows, etc.) that is not relevant to the experiment and is not redistributed here.

If you find issues, want to flag a regression, or want to discuss the seed-fragility result on additional bases or scales, please open an issue.
