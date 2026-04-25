#!/usr/bin/env bash
# Post-training: stand up a Cloud Run Job that runs the student-runner image
# with ADAPTER_GCS pointed at the newly-trained gen1_adapter.
# Produces gen1 inference outputs at gs://.../student_gen1_v2/failed_outputs.jsonl.

set -euo pipefail

PROJECT="${GCP_PROJECT:-${GCP_PROJECT}}"
REGION="${REGION:-us-central1}"
JOB_NAME="negentropic-student-gen1v2"
# Reuse the existing student-runner image — run_student.py is adapter-agnostic
IMAGE="gcr.io/${PROJECT}/negentropic-student-runner:latest"

echo "== 1/3 Verifying gen1_adapter exists in GCS =="
if ! gsutil ls ${GCS_BUCKET}/output/gen1_adapter/ >/dev/null 2>&1; then
    echo "ERROR: ${GCS_BUCKET}/output/gen1_adapter/ not found."
    echo "Run the trainer first (deploy.sh in this same directory)."
    exit 1
fi
echo "  OK"

echo "== 2/3 Creating/updating inference Cloud Run Job =="
gcloud run jobs describe "${JOB_NAME}" --region="${REGION}" --project="${PROJECT}" >/dev/null 2>&1 && \
    gcloud run jobs delete "${JOB_NAME}" --region="${REGION}" --project="${PROJECT}" --quiet || true

gcloud run jobs create "${JOB_NAME}" \
    --image="${IMAGE}" \
    --region="${REGION}" \
    --project="${PROJECT}" \
    --task-timeout=3600 \
    --cpu=8 \
    --memory=32Gi \
    --gpu=1 \
    --gpu-type=nvidia-l4 \
    --max-retries=1 \
    --parallelism=1 \
    --set-env-vars="HF_REPO=unsloth/llama-3.2-11b-vision-instruct-unsloth-bnb-4bit" \
    --set-env-vars="ADAPTER_GCS=${GCS_BUCKET}/output/gen1_adapter/" \
    --set-env-vars="PROMPTS_GCS=${GCS_BUCKET}/negentropic/gen0_corpus.jsonl" \
    --set-env-vars="OUT_GCS=${GCS_BUCKET}/output/student_gen1_v2/failed_outputs.jsonl" \
    --set-env-vars="MAX_NEW_TOKENS=256" \
    --set-env-vars="TEMPERATURE=0.7" \
    --set-secrets="HF_TOKEN=HF_TOKEN_WRITE:latest"

echo "== 3/3 Executing inference =="
gcloud run jobs execute "${JOB_NAME}" \
    --region="${REGION}" \
    --project="${PROJECT}" \
    --wait

echo "DONE. Gen-1 inference outputs at ${GCS_BUCKET}/output/student_gen1_v2/failed_outputs.jsonl"
echo ""
echo "Next: download locally and run the 4-arm judge:"
echo "  gsutil cp ${GCS_BUCKET}/output/student_gen1_v2/failed_outputs.jsonl services/negentropic/out/student_gen1_v2/"
echo "  export NEGENTROPIC_ANTHROPIC_API_KEY=\$(gcloud secrets versions access latest --secret=ANTHROPIC_API_KEY --project=${PROJECT})"
echo "  python3 -m services.negentropic.judge_four_arm --concurrency 6"
