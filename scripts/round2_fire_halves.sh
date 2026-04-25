#!/usr/bin/env bash
# Fire the 38 halved-chunk inference jobs for the 19 failed/cancelled original chunks.
# Each chunk is ~80 prompts → ~37 min inference → well under 1-hour GPU timeout.

set -euo pipefail

PROJECT="${GCP_PROJECT}"
INFER_REGION="us-central1"
GCS_BUCKET="${GCS_BUCKET}"
STUDENT_IMAGE="gcr.io/${PROJECT}/negentropic-student-runner:latest"

# Needed tuples: arm_abbr|seed|part  (19 total)
NEEDED=(
    "g1c|42|1"   "g1c|42|4"   "g1c|42|6"
    "g1c|1337|1" "g1c|1337|2" "g1c|1337|3" "g1c|1337|4" "g1c|1337|5"
    "g1c|2026|1"
    "g5o|42|1"   "g5o|42|3"
    "g5o|1337|1" "g5o|1337|3" "g5o|1337|5"
    "g5o|2026|1" "g5o|2026|3" "g5o|2026|4" "g5o|2026|5" "g5o|2026|6"
)

arm_full() {
    case "$1" in
        g1c) echo "gen1_continue" ;;
        g5o) echo "gen1p5_continue_orpo" ;;
    esac
}

FIRED=0
for tuple in "${NEEDED[@]}"; do
    IFS='|' read -r abbr seed part <<< "$tuple"
    arm=$(arm_full "$abbr")

    for half in a b; do
        JOB_NAME="ni-${abbr}-s${seed}-p${part}${half}"
        ADAPTER_GCS="${GCS_BUCKET}/output/${arm}_s${seed}_adapter/"
        PROMPTS_GCS="${GCS_BUCKET}/negentropic/ood_conf953_part${part}${half}.jsonl"
        OUT_GCS="${GCS_BUCKET}/output/student_seed_replication/${arm}_s${seed}_part${part}${half}.jsonl"

        # Skip if output already exists
        if gsutil ls "${OUT_GCS}" >/dev/null 2>&1; then
            echo "  ↺ ${JOB_NAME} (output exists)"
            continue
        fi

        # Env vars — comma-joined with ^@^ delimiter
        ENV_PAIRS=(
            "ADAPTER_GCS=${ADAPTER_GCS}"
            "PROMPTS_GCS=${PROMPTS_GCS}"
            "OUT_GCS=${OUT_GCS}"
            "HF_REPO=unsloth/llama-3.2-11b-vision-instruct-unsloth-bnb-4bit"
            "MAX_NEW_TOKENS=256"
            "TEMPERATURE=0.7"
            "INFERENCE_SEED=${seed}"
        )
        ENV_ARG="--set-env-vars=^@^$(IFS='@'; echo "${ENV_PAIRS[*]}")"

        # Delete stale
        gcloud run jobs describe "${JOB_NAME}" --region="${INFER_REGION}" --project="${PROJECT}" >/dev/null 2>&1 && \
            gcloud run jobs delete "${JOB_NAME}" --region="${INFER_REGION}" --project="${PROJECT}" --quiet >/dev/null 2>&1 || true

        gcloud run jobs create "${JOB_NAME}" \
            --image="${STUDENT_IMAGE}" \
            --region="${INFER_REGION}" \
            --project="${PROJECT}" \
            --task-timeout=3600 \
            --cpu=8 \
            --memory=32Gi \
            --gpu=1 \
            --gpu-type=nvidia-l4 \
            --no-gpu-zonal-redundancy \
            --max-retries=1 \
            --parallelism=1 \
            ${ENV_ARG} \
            --set-secrets="HF_TOKEN=HF_TOKEN_WRITE:latest" \
            >/dev/null 2>&1

        gcloud run jobs execute "${JOB_NAME}" \
            --region="${INFER_REGION}" --project="${PROJECT}" --async >/dev/null 2>&1

        echo "  → fired ${JOB_NAME}"
        FIRED=$((FIRED+1))
    done
done

echo ""
echo "Fired ${FIRED} halved inference jobs."
echo "Quota 16 concurrent → ~3 waves at ~40 min = ~2 hours wall-clock."
