#!/usr/bin/env bash
# Round 2 Phase 2 — Parallel chunked inference (fixes 1-hr GPU Cloud Run timeout).
#
# 953-prompt corpus split into 6 chunks of ~159 prompts each.
# 6 arms × 6 chunks = 36 Cloud Run Jobs, fired in parallel.
# Each chunk runs <= 30 min (well under the 3600s GPU task-timeout).
#
# L4 quota on curator: 16 concurrent. Waves: 36/16 ≈ 2.25 rounds → ~75 min wall-clock.
#
# Cost: ~$22 total (same as serial, just time-compressed).
#
# Pre-reqs (verify before firing):
#   - All 6 adapters exist: gen1_continue_s{42,1337,2026}_adapter/
#                           gen1p5_continue_orpo_s{42,1337,2026}_adapter/
#   - Corpus chunks exist in GCS: ood_conf953_part{1..6}.jsonl
#
# Post-phase: concatenate chunks → single per-arm JSONL → verifier → aggregate.

set -euo pipefail

PROJECT="${GCP_PROJECT:-${GCP_PROJECT}}"
INFER_REGION="${INFER_REGION:-us-central1}"
GCS_BUCKET="${GCS_BUCKET:-${GCS_BUCKET}}"
STUDENT_IMAGE="gcr.io/${PROJECT}/negentropic-student-runner:latest"

ARMS=(gen1_continue gen1p5_continue_orpo)
SEEDS=(42 1337 2026)
CHUNKS=(1 2 3 4 5 6)

OUT_DIR="${REPO_ROOT}/out/seed_replication"
mkdir -p "${OUT_DIR}/student"

# --- Pre-flight -------------------------------------------------------------
echo "=== Pre-flight: 6 adapters ==="
MISSING=0
for arm in "${ARMS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        path="${GCS_BUCKET}/output/${arm}_s${seed}_adapter/adapter_config.json"
        if gsutil ls "$path" >/dev/null 2>&1; then
            echo "  ✓ ${arm}_s${seed}"
        else
            echo "  ✗ MISSING ${arm}_s${seed}"
            MISSING=$((MISSING+1))
        fi
    done
done
if [[ $MISSING -gt 0 ]]; then
    echo "ERROR: $MISSING adapters missing, aborting."
    exit 1
fi

echo ""
echo "=== Pre-flight: 6 corpus chunks ==="
for i in "${CHUNKS[@]}"; do
    if gsutil ls "${GCS_BUCKET}/negentropic/ood_conf953_part${i}.jsonl" >/dev/null 2>&1; then
        echo "  ✓ part${i}"
    else
        echo "  ✗ MISSING part${i}"
        exit 1
    fi
done

# --- PHASE A: Fire 36 jobs in parallel -------------------------------------
echo ""
echo "=== PHASE A: Creating and firing 36 parallel inference jobs (async) ==="
JOB_NAMES=()

for arm in "${ARMS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        for chunk in "${CHUNKS[@]}"; do
            ADAPTER_GCS="${GCS_BUCKET}/output/${arm}_s${seed}_adapter/"
            PROMPTS_GCS="${GCS_BUCKET}/negentropic/ood_conf953_part${chunk}.jsonl"
            OUT_GCS="${GCS_BUCKET}/output/student_seed_replication/${arm}_s${seed}_part${chunk}.jsonl"
            # Cloud Run job name must be <= 49 chars
            # abbreviate: gen1_continue → g1c; gen1p5_continue_orpo → g5o
            if [[ "$arm" == "gen1_continue" ]]; then
                arm_abbr="g1c"
            else
                arm_abbr="g5o"
            fi
            JOB_NAME="ni-${arm_abbr}-s${seed}-p${chunk}"

            # Skip if output already exists (idempotent)
            if gsutil ls "${OUT_GCS}" >/dev/null 2>&1; then
                echo "  ↺ ${JOB_NAME} output exists, skipping"
                continue
            fi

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

            # Create with 1-hour GPU task-timeout (max allowed)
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

            # Fire ASYNC
            gcloud run jobs execute "${JOB_NAME}" \
                --region="${INFER_REGION}" --project="${PROJECT}" --async >/dev/null 2>&1

            echo "  → fired ${JOB_NAME}"
            JOB_NAMES+=("${JOB_NAME}")
        done
    done
done

TOTAL_JOBS=${#JOB_NAMES[@]}
echo ""
echo "Fired ${TOTAL_JOBS} jobs. L4 quota 16 concurrent — expect ~3 waves at ~30 min each."

# --- PHASE B: Poll for completion ------------------------------------------
echo ""
echo "=== PHASE B: Polling every 5 min for all 36 executions to complete ==="
while true; do
    DONE=0
    FAILED=0
    RUNNING=0
    for jn in "${JOB_NAMES[@]}"; do
        # Check latest execution status
        status=$(gcloud run jobs executions list --job="${jn}" \
            --region="${INFER_REGION}" --project="${PROJECT}" \
            --limit=1 --format="value(status.succeededCount,status.failedCount)" 2>/dev/null || echo "	")
        succ="${status%%$'\t'*}"
        fail="${status##*$'\t'}"
        if [[ "${succ}" == "1" ]]; then
            DONE=$((DONE+1))
        elif [[ "${fail}" == "1" ]]; then
            FAILED=$((FAILED+1))
        else
            RUNNING=$((RUNNING+1))
        fi
    done
    echo "$(date -u +%H:%M:%S) — ${DONE} done / ${RUNNING} running / ${FAILED} failed / ${TOTAL_JOBS} total"
    if [[ $((DONE + FAILED)) -eq ${TOTAL_JOBS} ]]; then
        break
    fi
    sleep 300
done

if [[ $FAILED -gt 0 ]]; then
    echo ""
    echo "WARNING: ${FAILED} jobs failed. Check logs before proceeding."
    # List failing jobs
    for jn in "${JOB_NAMES[@]}"; do
        fail=$(gcloud run jobs executions list --job="${jn}" \
            --region="${INFER_REGION}" --project="${PROJECT}" \
            --limit=1 --format="value(status.failedCount)" 2>/dev/null)
        [[ "${fail}" == "1" ]] && echo "  FAILED: ${jn}"
    done
fi

# --- PHASE C: Download + concatenate per-arm chunks ------------------------
echo ""
echo "=== PHASE C: Concatenate 6 chunks per arm into single JSONL ==="
for arm in "${ARMS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        LOCAL_OUT="${OUT_DIR}/student/${arm}_s${seed}.jsonl"
        : > "${LOCAL_OUT}"  # truncate
        for chunk in "${CHUNKS[@]}"; do
            src="${GCS_BUCKET}/output/student_seed_replication/${arm}_s${seed}_part${chunk}.jsonl"
            if gsutil ls "${src}" >/dev/null 2>&1; then
                gsutil cat "${src}" >> "${LOCAL_OUT}" 2>/dev/null
            else
                echo "  WARNING: missing ${src}"
            fi
        done
        count=$(wc -l < "${LOCAL_OUT}")
        echo "  ${arm}_s${seed}: ${count} records → ${LOCAL_OUT}"
    done
done

# --- PHASE D: Verifier-grounded scoring + seed-variance aggregate ----------
echo ""
echo "=== PHASE D: Verifier scoring + seed-variance contrast ==="
python3 <<PYEOF
import json, sys, pathlib, math
from collections import defaultdict
from statistics import mean, stdev

sys.path.insert(0, "${REPO_ROOT}/analysis")
from verifier_grounded_v2_conf953 import verify_math, verify_humaneval, verify_mmlu

OUT_DIR = pathlib.Path("${OUT_DIR}")
STU = OUT_DIR / "student"

CORPUS = pathlib.Path("${REPO_ROOT}/out/student_conf953/ood_confirmatory_953.jsonl")
corpus = {json.loads(l)["_record_id"]: json.loads(l) for l in CORPUS.read_text().splitlines() if l.strip()}

results = defaultdict(lambda: defaultdict(lambda: {"total": 0, "correct": 0}))
for stu_path in sorted(STU.glob("*.jsonl")):
    key = stu_path.stem
    for line in stu_path.read_text().splitlines():
        if not line.strip(): continue
        r = json.loads(line)
        eid = r.get("event_id") or r.get("_record_id")
        if eid not in corpus: continue
        rec = corpus[eid]
        if not rec.get("_verifier_grounded"): continue
        src = rec["_corpus_source"]
        if src.startswith("MATH"): v, b = verify_math, "MATH"
        elif src.startswith("HumanEval"): v, b = verify_humaneval, "HumanEval+"
        elif src.startswith("MMLU"): v, b = verify_mmlu, "MMLU-Pro"
        else: continue
        passed = v(r["student_output"], rec)
        results[key][b]["total"] += 1
        results[key]["ALL"]["total"] += 1
        if passed:
            results[key][b]["correct"] += 1
            results[key]["ALL"]["correct"] += 1

out_path = OUT_DIR / "verifier_seed_replication.json"
out_path.write_text(json.dumps({k: dict(v) for k, v in results.items()}, indent=2))
print(f"wrote {out_path}")
print()

def arm_seeds(name):
    return {int(k.rsplit("_s",1)[1]): results[k] for k in results if k.startswith(name + "_s")}

def rates(per_seed, bucket="ALL"):
    return [100 * per_seed[s][bucket]["correct"] / per_seed[s][bucket]["total"] for s in sorted(per_seed)]

sft = arm_seeds("gen1_continue")
orpo = arm_seeds("gen1p5_continue_orpo")
print(f"{'Arm':<32} {'Mean%':<10} {'Std%':<10} {'Per-seed':<30}")
for name, per_seed in [("Gen-1-continue SFT (fp16)", sft), ("Gen-1.5-continue-ORPO (fp16)", orpo)]:
    r = rates(per_seed)
    if r:
        m = mean(r); s = stdev(r) if len(r) >= 2 else 0
        print(f"{name:<32} {m:<10.2f} {s:<10.2f} {str([round(x,2) for x in r]):<30}")

if sft and orpo and len(sft) == len(orpo) >= 2:
    sft_r = rates(sft); orpo_r = rates(orpo)
    diffs = [sft_r[i] - orpo_r[i] for i in range(len(sft_r))]
    n = len(diffs); m_diff = mean(diffs); sd_diff = stdev(diffs)
    se = sd_diff / math.sqrt(n)
    tcrit = 4.303 if n == 3 else 12.706  # two-tail 95%, df=n-1
    ci_half = tcrit * se
    print(f"\nfp16-matched seed-variance contrast (SFT - ORPO):")
    print(f"  mean: {m_diff:+.2f}pp   std: {sd_diff:.2f}pp")
    print(f"  95% CI (t-dist, n={n}): [{m_diff - ci_half:+.2f}, {m_diff + ci_half:+.2f}]")
    crosses = m_diff - ci_half < 0 < m_diff + ci_half
    print(f"  crosses zero: {crosses}")
PYEOF

echo ""
echo "=== DONE ==="
echo "  ${OUT_DIR}/verifier_seed_replication.json"
echo "  ${OUT_DIR}/student/*.jsonl (6 files, concatenated)"
