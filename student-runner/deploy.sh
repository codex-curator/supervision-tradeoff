#!/usr/bin/env bash
# Deploy the student-runner as a Cloud Run Job with L4 GPU.
# One-shot: build image, register job, execute, sleep.

set -euo pipefail

PROJECT="${GCP_PROJECT:-${GCP_PROJECT}}"
REGION="${REGION:-us-central1}"
JOB_NAME="negentropic-student-runner"
IMAGE="gcr.io/${PROJECT}/${JOB_NAME}:latest"

echo "== 1/4 Building container image =="
gcloud builds submit --tag "${IMAGE}" --project="${PROJECT}" --timeout=1800s

echo "== 2/4 Uploading 100-prompt corpus to GCS =="
# Upload the canonical 100-record corpus that the Zenodo deposit was made from
CORPUS_SRC="$(dirname "$0")/../deposit/nest_corpus_v2_gen0.jsonl"
gsutil cp "${CORPUS_SRC}" ${GCS_BUCKET}/negentropic/gen0_corpus.jsonl

echo "== 3/4 Creating/updating Cloud Run Job =="
# Delete existing job if present (recreate for clean state)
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
    --set-env-vars="HF_REPO=meta-llama/Llama-3.2-11B-Vision-Instruct" \
    --set-env-vars="ADAPTER_GCS=${GCS_BUCKET}/output/group_b_adapter/" \
    --set-env-vars="PROMPTS_GCS=${GCS_BUCKET}/negentropic/gen0_corpus.jsonl" \
    --set-env-vars="OUT_GCS=${GCS_BUCKET}/output/student_gen1/failed_outputs.jsonl" \
    --set-env-vars="MAX_NEW_TOKENS=256" \
    --set-env-vars="TEMPERATURE=0.7" \
    --set-secrets="HF_TOKEN=HF_TOKEN_WRITE:latest"

echo "== 4/4 Executing job =="
gcloud run jobs execute "${JOB_NAME}" \
    --region="${REGION}" \
    --project="${PROJECT}" \
    --wait

echo "DONE. Results at ${GCS_BUCKET}/output/student_gen1/failed_outputs.jsonl"
