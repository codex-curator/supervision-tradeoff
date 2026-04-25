#!/usr/bin/env bash
# Round 2 — 3-seed replication of the fp16-matched Supervision Tradeoff pair.
#
# Closes red-team Critical #2: all single-seed pairwise verifier difference
# CIs cross zero at N=703. Reviewer asks: mean ± std per arm; recompute the
# fp16-matched contrast with a seed-variance CI.
#
# WHAT RUNS:
#   2 arms × 3 seeds = 6 training jobs on A100 40GB non-SPOT us-central1-f
#     Arm 1: Gen-1-continue SFT (fp16 merged Group B base) via train_gen1_continue.py
#     Arm 2: Gen-1.5-continue-ORPO (fp16 merged Group B base) via train_gen1_orpo.py
#     Seeds: 42, 1337, 2026
#   6 inference jobs on L4 (each re-runs the 953-prompt OOD corpus)
#   Verifier-grounded scoring (deterministic; no LLM judge needed)
#   Aggregate: mean ± std per arm on verifier-ALL, with seed-variance CI on
#              the fp16-matched difference (Gen-1-continue minus Gen-1.5-continue-ORPO)
#
# HARDWARE RATIONALE:
#   A100 non-SPOT us-central1-f for training (per 2026-04-22 lesson: SPOT
#   preempts and us-central1-a stocks out). Each training is <30 min so the
#   non-SPOT budget is small.
#   L4 for inference (canonical student-runner image already deployed).
#
# COST ESTIMATE:
#   Training: 6 × ~25 min on A100 @ ~$4/hr ≈ $10
#   Inference: 6 × ~6 hr on L4 @ ~$0.60/hr ≈ $22
#   Total: ~$30–35 compute; NO LLM judging needed (verifier is deterministic)
#
# WALL-CLOCK (serial, no preemption):
#   Training phase: 6 × 30 min chained = 3 hours
#   Inference phase: 6 × 6 hours = 36 hours (can parallelize across 2–3 L4s)
#
# TO FIRE:
#   cd ${MONOREPO_ROOT}
#   bash services/negentropic/scripts/round2_seed_replication.sh
#
# The script is idempotent on the "describe-then-delete-then-create" Cloud Run
# Job pattern inherited from trainer/deploy.sh. Re-running picks up from the
# last failed step after preemption.

set -euo pipefail

# --- CONFIG ---
PROJECT="${GCP_PROJECT:-${GCP_PROJECT}}"
TRAIN_REGION="${TRAIN_REGION:-us-central1}"     # Cloud Run Jobs region (A100 via CR-Jobs GPU)
INFER_REGION="${INFER_REGION:-us-central1}"     # L4 availability
# NOTE: The 2026-04-22 "us-central1-f" rule applied to Compute Engine VMs for
# long A100 jobs where zonal stockouts and SPOT preemption hurt. Cloud Run
# Jobs uses region granularity; us-central1 is the right value here.
GCS_BUCKET="${GCS_BUCKET:-${GCS_BUCKET}}"
CORPUS_953="${CORPUS_953:-${GCS_BUCKET}/negentropic/ood_confirmatory_953.jsonl}"
TRAIN_CORPUS="${TRAIN_CORPUS:-${GCS_BUCKET}/negentropic/nest_corpus_gen1_train.jsonl}"
GROUP_B_MERGED="${GROUP_B_MERGED:-${GCS_BUCKET}/output/group_b_merged_16bit/}"

TRAINER_IMAGE="gcr.io/${PROJECT}/negentropic-gen1-trainer:v4"  # v4 is the newest tag and honors the ENTRY_SCRIPT env var; :latest predates it and always runs train_gen1.py regardless of overrides
STUDENT_IMAGE="gcr.io/${PROJECT}/negentropic-student-runner:latest"

# Arms × seeds to replicate
SEEDS=(42 1337 2026)

# arm_name | ENTRY_SCRIPT | HF_REPO override (empty = use trainer default) | GPU type
# Cloud Run Jobs GPU support: only nvidia-l4 and nvidia-rtx-pro-6000.
# SFT fp16 merged (22GB base) + LoRA: fits on L4 (22GB) per prior Gen-1-continue run.
# ORPO fp16 merged + preference-pair forward: exceeds L4, needs RTX Pro 6000 (48GB).
ARMS=(
    "gen1_continue|train_gen1_continue.py||nvidia-l4"
    "gen1p5_continue_orpo|train_gen1_orpo.py|${GROUP_B_MERGED}|nvidia-rtx-pro-6000"
)

OUT_DIR="${REPO_ROOT}/out/seed_replication"
mkdir -p "${OUT_DIR}"

echo "=========================================================================="
echo "Round 2 — 3-seed replication of fp16-matched pair"
echo "  Arms:  Gen-1-continue (SFT, fp16), Gen-1.5-continue-ORPO (fp16)"
echo "  Seeds: ${SEEDS[*]}"
echo "  Target: seed-variance CI on the fp16-matched verifier contrast"
echo "=========================================================================="

# --- PHASE 1: TRAINING (6 jobs, sequential on A100 non-SPOT) ----------------

echo
echo "=== PHASE 1/4: Training 6 adapters on Cloud Run Jobs (region: ${TRAIN_REGION}) ==="
for arm_entry in "${ARMS[@]}"; do
    IFS='|' read -r arm_name entry_script hf_repo_override gpu_type <<< "${arm_entry}"

    for seed in "${SEEDS[@]}"; do
        JOB_NAME="neg-train-${arm_name//_/-}-s${seed}"
        ADAPTER_OUT="${GCS_BUCKET}/output/${arm_name}_s${seed}_adapter/"

        echo "→ [${arm_name} seed=${seed} ENTRY_SCRIPT=${entry_script}] adapter → ${ADAPTER_OUT}"

        # Skip if adapter already exists (idempotent resume after preemption)
        if gsutil ls "${ADAPTER_OUT}adapter_config.json" >/dev/null 2>&1; then
            echo "   ↺ already exists; skipping training"
            continue
        fi

        # Delete prior job revision if present
        gcloud run jobs describe "${JOB_NAME}" --region="${TRAIN_REGION}" --project="${PROJECT}" >/dev/null 2>&1 && \
            gcloud run jobs delete "${JOB_NAME}" --region="${TRAIN_REGION}" --project="${PROJECT}" --quiet || true

        # Build a SINGLE comma-joined --set-env-vars string. gcloud's repeated
        # --set-env-vars flags REPLACE rather than append (each call clears prior
        # vars), so we must pack all pairs into one flag separated by commas.
        ENV_PAIRS=(
            "ENTRY_SCRIPT=${entry_script}"
            "NEST_RECORDS_GCS=${TRAIN_CORPUS}"
            "OUTPUT_ADAPTER_GCS=${ADAPTER_OUT}"
            "STATS_GCS=${GCS_BUCKET}/output/${arm_name}_s${seed}_stats.json"
            "SEED=${seed}"
        )
        # Only override HF_REPO for arms whose trainer default is wrong (ORPO)
        if [[ -n "${hf_repo_override}" ]]; then
            ENV_PAIRS+=("HF_REPO=${hf_repo_override}")
        fi
        # Use ^@^ as delimiter so commas inside values (e.g. URLs) don't confuse gcloud
        ENV_VAR_ARG="--set-env-vars=^@^$(IFS='@'; echo "${ENV_PAIRS[*]}")"

        # RTX Pro 6000 requires min CPU=20 and memory≥32Gi (Cloud Run Jobs GPU sizing)
        if [[ "${gpu_type}" == "nvidia-rtx-pro-6000" ]]; then
            CPU_VAL=20
            MEM_VAL=80Gi
        else
            CPU_VAL=8
            MEM_VAL=32Gi
        fi

        gcloud run jobs create "${JOB_NAME}" \
            --image="${TRAINER_IMAGE}" \
            --region="${TRAIN_REGION}" \
            --project="${PROJECT}" \
            --task-timeout=3600 \
            --cpu="${CPU_VAL}" \
            --memory="${MEM_VAL}" \
            --gpu=1 \
            --gpu-type="${gpu_type}" \
            --no-gpu-zonal-redundancy \
            --max-retries=0 \
            --parallelism=1 \
            ${ENV_VAR_ARG} \
            --set-secrets="HF_TOKEN=HF_TOKEN_WRITE:latest"

        gcloud run jobs execute "${JOB_NAME}" \
            --region="${TRAIN_REGION}" --project="${PROJECT}" --wait

        echo "   ✓ trained ${arm_name} seed=${seed}"
    done
done

echo
echo "=== PHASE 2/4: Inference on 953-prompt OOD for each adapter (L4) ==="

for arm_entry in "${ARMS[@]}"; do
    IFS='|' read -r arm_name _unused1 _unused2 <<< "${arm_entry}"
    for seed in "${SEEDS[@]}"; do
        ADAPTER_GCS="${GCS_BUCKET}/output/${arm_name}_s${seed}_adapter/"
        OUT_GCS="${GCS_BUCKET}/output/student_seed_replication/${arm_name}_s${seed}.jsonl"
        JOB_NAME="neg-infer-${arm_name//_/-}-s${seed}"

        echo "→ Inference ${arm_name} s${seed} → ${OUT_GCS}"

        # Skip if output already exists
        if gsutil ls "${OUT_GCS}" >/dev/null 2>&1; then
            echo "   ↺ output exists; skipping"
            continue
        fi

        gcloud run jobs describe "${JOB_NAME}" --region="${INFER_REGION}" --project="${PROJECT}" >/dev/null 2>&1 && \
            gcloud run jobs delete "${JOB_NAME}" --region="${INFER_REGION}" --project="${PROJECT}" --quiet || true

        gcloud run jobs create "${JOB_NAME}" \
            --image="${STUDENT_IMAGE}" \
            --region="${INFER_REGION}" \
            --project="${PROJECT}" \
            --task-timeout=21600 \
            --cpu=8 \
            --memory=32Gi \
            --gpu=1 \
            --gpu-type=nvidia-l4 \
            --no-gpu-zonal-redundancy \
            --max-retries=1 \
            --parallelism=1 \
            --set-env-vars="HF_REPO=unsloth/llama-3.2-11b-vision-instruct-unsloth-bnb-4bit" \
            --set-env-vars="ADAPTER_GCS=${ADAPTER_GCS}" \
            --set-env-vars="PROMPTS_GCS=${CORPUS_953}" \
            --set-env-vars="OUT_GCS=${OUT_GCS}" \
            --set-env-vars="MAX_NEW_TOKENS=256" \
            --set-env-vars="TEMPERATURE=0.7" \
            --set-env-vars="INFERENCE_SEED=${seed}" \
            --set-secrets="HF_TOKEN=HF_TOKEN_WRITE:latest"

        gcloud run jobs execute "${JOB_NAME}" \
            --region="${INFER_REGION}" --project="${PROJECT}" --wait

        # Download locally for analysis
        mkdir -p "${OUT_DIR}/student"
        gsutil cp "${OUT_GCS}" "${OUT_DIR}/student/${arm_name}_s${seed}.jsonl"
        echo "   ✓ ${arm_name} s${seed} landed locally at ${OUT_DIR}/student/${arm_name}_s${seed}.jsonl"
    done
done

echo
echo "=== PHASE 3/4: Verifier-grounded scoring (deterministic) ==="
python3 <<PYEOF
import json, subprocess, re, pathlib
from collections import defaultdict

ROOT = pathlib.Path("${OUT_DIR}")
STU = ROOT / "student"
OUT = ROOT / "verifier_seed_replication.json"

# Load 953 corpus metadata (ground truth + verifier flags)
CORPUS = pathlib.Path("${REPO_ROOT}/out/student_conf953/ood_confirmatory_953.jsonl")
corpus = {}
for line in CORPUS.read_text().splitlines():
    if line.strip():
        r = json.loads(line)
        corpus[r["_record_id"]] = r

# Reuse existing verifier code path
import sys
sys.path.insert(0, "${REPO_ROOT}/analysis")
from verifier_grounded_v2_conf953 import verify_math, verify_humaneval, verify_mmlu

results = defaultdict(lambda: defaultdict(lambda: {"total":0, "correct":0}))

for stu_path in sorted(STU.glob("*.jsonl")):
    key = stu_path.stem  # e.g. gen1_continue_s42
    for line in stu_path.read_text().splitlines():
        if not line.strip(): continue
        r = json.loads(line)
        eid = r["event_id"]
        if eid not in corpus: continue
        rec = corpus[eid]
        if not rec.get("_verifier_grounded"): continue
        src = rec["_corpus_source"]
        if src.startswith("MATH"): v, bucket = verify_math, "MATH"
        elif src.startswith("HumanEval"): v, bucket = verify_humaneval, "HumanEval+"
        elif src.startswith("MMLU"): v, bucket = verify_mmlu, "MMLU-Pro"
        else: continue
        passed = v(r["student_output"], rec)
        results[key][bucket]["total"] += 1
        results[key]["ALL"]["total"] += 1
        if passed:
            results[key][bucket]["correct"] += 1
            results[key]["ALL"]["correct"] += 1

out = {k: dict(v) for k, v in results.items()}
OUT.write_text(json.dumps(out, indent=2))
print(f"wrote {OUT}")
print()
print(f"{'Run':<30} {'ALL':<12} {'MATH':<12} {'HumanEval+':<14} {'MMLU-Pro':<12}")
for key in sorted(out):
    d = out[key]
    def pct(b):
        t = d.get(b, {"total":0}).get("total", 0)
        c = d.get(b, {"correct":0}).get("correct", 0)
        return f"{100*c/t:.1f}%" if t else "--"
    print(f"{key:<30} {pct('ALL'):<12} {pct('MATH'):<12} {pct('HumanEval+'):<14} {pct('MMLU-Pro'):<12}")
PYEOF

echo
echo "=== PHASE 4/4: Seed-variance aggregate + CI on fp16-matched difference ==="
python3 <<PYEOF
import json, math, pathlib
from statistics import mean, stdev

VR = pathlib.Path("${OUT_DIR}/verifier_seed_replication.json")
d = json.loads(VR.read_text())

def arm_seeds(arm_name):
    return {int(k.rsplit("_s",1)[1]): v for k,v in d.items() if k.startswith(arm_name + "_s")}

sft = arm_seeds("gen1_continue")
orpo = arm_seeds("gen1p5_continue_orpo")

def rates(per_seed, bucket="ALL"):
    return [100 * per_seed[s][bucket]["correct"] / per_seed[s][bucket]["total"] for s in sorted(per_seed)]

print(f"{'Arm':<30} {'Mean %':<10} {'Std %':<10} {'Seeds':<30}")
for name, per_seed in [("Gen-1-continue SFT (fp16)", sft), ("Gen-1.5-continue-ORPO (fp16)", orpo)]:
    r = rates(per_seed)
    m = mean(r); s = stdev(r) if len(r) >= 2 else 0
    print(f"{name:<30} {m:<10.2f} {s:<10.2f} {str([round(x,1) for x in r]):<30}")

# Per-seed paired difference (SFT - ORPO on matched seed); report mean + 95% CI on the mean via t-dist
sft_r, orpo_r = rates(sft), rates(orpo)
diffs = [sft_r[i] - orpo_r[i] for i in range(len(sft_r))]
n = len(diffs)
m_diff = mean(diffs)
sd_diff = stdev(diffs) if n >= 2 else 0
se = sd_diff / math.sqrt(n) if n > 0 else 0
# t-critical for n-1 df at 95%: 12.71 for n=2, 4.30 for n=3; use 4.30 as upper-bound approximation for n=3
tcrit_n3 = 4.303
ci_half = tcrit_n3 * se
print(f"\nfp16-matched seed-variance contrast (SFT - ORPO):")
print(f"  mean of seed-paired differences: {m_diff:+.2f}pp")
print(f"  std of seed-paired differences:  {sd_diff:.2f}pp")
print(f"  95% CI on mean (t-dist, n=3):    [{m_diff - ci_half:+.2f}, {m_diff + ci_half:+.2f}]")
print(f"  CROSSES ZERO: {m_diff - ci_half < 0 < m_diff + ci_half}")
print()
print("Integration target: paper Table 1 (Supervision Tradeoff), §3 abstract, §13 Limitations")
PYEOF

echo
echo "=========================================================================="
echo "Round 2 COMPLETE"
echo "  Adapters: ${GCS_BUCKET}/output/{gen1_continue,gen1p5_continue_orpo}_s{42,1337,2026}_adapter/"
echo "  Outputs:  ${OUT_DIR}/student/"
echo "  Verifier: ${OUT_DIR}/verifier_seed_replication.json"
echo "=========================================================================="
echo "Next: integrate mean ± std into paper Table 1 (§3) and §13 Limitations."
echo "If the fp16-matched contrast 95% CI excludes zero across seeds → Tradeoff claim hardened."
echo "If CI still crosses zero → reframe as 'verifier-judge divergence is seed-dependent in this setup'."
