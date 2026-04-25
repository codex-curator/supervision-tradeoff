#!/usr/bin/env bash
# Deploy Gen-1 trainer as a Cloud Run Job with L4 GPU.
# One-shot: upload corpus, build image, register job, execute.

set -euo pipefail

PROJECT="${GCP_PROJECT:-${GCP_PROJECT}}"
REGION="${REGION:-us-central1}"
JOB_NAME="negentropic-gen1-trainer"
IMAGE="gcr.io/${PROJECT}/${JOB_NAME}:latest"
CONTINUE_FROM_GROUP_B="${CONTINUE_FROM_GROUP_B:-false}"

echo "== 1/4 Uploading 459-record NEST training corpus to GCS =="
# Build a JSONL from services/negentropic/out/{real,benchmark,benchmark_v2,benchmark_v3}/*.json
TRAINER_DIR="$(dirname "$0")"
CORPUS_LOCAL="/tmp/nest_corpus_gen1_train.jsonl"
python3 - <<PY
import json, pathlib
admitted_subdirs = ("real", "benchmark", "benchmark_v2", "benchmark_v3")
root = pathlib.Path("$TRAINER_DIR/..") / "out"
records = []
for sub in admitted_subdirs:
    for p in sorted((root / sub).glob("*.json")):
        if p.name == "summary.json":
            continue
        records.append(json.loads(p.read_text(encoding="utf-8")))
print(f"packing {len(records)} records into JSONL")
with open("$CORPUS_LOCAL", "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
PY
gsutil cp "${CORPUS_LOCAL}" ${GCS_BUCKET}/negentropic/nest_corpus_gen1_train.jsonl

echo "== 2/4 Building container image =="
gcloud builds submit --tag "${IMAGE}" --project="${PROJECT}" --timeout=1800s "${TRAINER_DIR}"

echo "== 3/4 Creating/updating Cloud Run Job =="
gcloud run jobs describe "${JOB_NAME}" --region="${REGION}" --project="${PROJECT}" >/dev/null 2>&1 && \
    gcloud run jobs delete "${JOB_NAME}" --region="${REGION}" --project="${PROJECT}" --quiet || true

gcloud run jobs create "${JOB_NAME}" \
    --image="${IMAGE}" \
    --region="${REGION}" \
    --project="${PROJECT}" \
    --task-timeout=7200 \
    --cpu=8 \
    --memory=32Gi \
    --gpu=1 \
    --gpu-type=nvidia-l4 \
    --max-retries=0 \
    --parallelism=1 \
    --set-env-vars="HF_REPO=unsloth/llama-3.2-11b-vision-instruct-unsloth-bnb-4bit" \
    --set-env-vars="NEST_RECORDS_GCS=${GCS_BUCKET}/negentropic/nest_corpus_gen1_train.jsonl" \
    --set-env-vars="OUTPUT_ADAPTER_GCS=${GCS_BUCKET}/output/gen1_adapter/" \
    --set-env-vars="STATS_GCS=${GCS_BUCKET}/output/gen1_stats.json" \
    --set-env-vars="STARTING_ADAPTER_GCS=${GCS_BUCKET}/output/group_b_adapter/" \
    --set-env-vars="CONTINUE_FROM_GROUP_B=${CONTINUE_FROM_GROUP_B}" \
    --set-secrets="HF_TOKEN=HF_TOKEN_WRITE:latest"

echo "== 4/4 Executing job =="
gcloud run jobs execute "${JOB_NAME}" \
    --region="${REGION}" \
    --project="${PROJECT}" \
    --wait

echo "DONE. Gen-1 adapter at ${GCS_BUCKET}/output/gen1_adapter/"
