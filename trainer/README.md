# Negentropic Gen-1 Trainer (scaffold)

**Status**: awaiting Gemini Deep Research output (prompt dispatched 2026-04-18).
Scaffold only — `train_gen1.py` raises `NotImplementedError` at step 3 until the
4 TODO[G?] decision blocks are resolved.

## Decision blocks pending

| TODO tag | Gemini Q | What it resolves |
|---|---|---|
| `TODO[G1]` | Q1 | Vision adapter + text-only data — Path A (Unsloth no-image), B (merge + TRL text-mode), C (1x1 PIL shim) |
| `TODO[G2]` | Q2 | NEST training format — (a) full JSON / (b) correction only / (c) fused NL / (d) other |
| `TODO[G3]` | Q3 | Tooling — Unsloth / TRL+PEFT / Axolotl / LLaMA-Factory / torchtune / llama-recipes |
| `TODO[G5]` | Q5 | Corpus-level augmentation — delimiters, filters, duplication, negatives |

## Load-bearing decisions already locked

- Base weights: `unsloth/llama-3.2-11b-vision-instruct-unsloth-bnb-4bit` (bound by Group B adapter config)
- Starting LoRA: `${GCS_BUCKET}/output/group_b_adapter/` (continue, not reinit)
- Output: `${GCS_BUCKET}/output/gen1_adapter/`
- Hardware: NVIDIA L4 24GB, Cloud Run Job us-central1
- `torch.distributed.tensor` shim: required, do not remove

## Dry-run (works now, no GPU needed)

```bash
cd ${MONOREPO_ROOT}
python3 -m services.negentropic.trainer.train_gen1 --dry-run
```

Prints first rendered NEST → messages conversation so you can eyeball the
format before committing GPU time.

## After Gemini returns

1. Fill in each `TODO[G?]` block with Gemini's recommendation
2. Replace `nest_to_messages()` if format decision ≠ (c)
3. Replace the `raise NotImplementedError` with the chosen loader path (A/B/C)
4. Add `Dockerfile` + `requirements.txt` + `deploy.sh` matching
   `services/negentropic/student-runner/` pattern
5. Create Cloud Run Job: `negentropic-gen1-trainer`
6. Execute (`gcloud run jobs execute ... --wait`), expected ~30-45 min on L4
7. Once Gen-1 adapter lands in GCS, spin up `negentropic-student-gen1` inference
   job and extend `judge_three_arm.py` to 4-arm scoring
