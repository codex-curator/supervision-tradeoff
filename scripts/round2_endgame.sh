#!/usr/bin/env bash
# Endgame orchestrator: waits for halved-chunk inference to finish, concatenates,
# scores, computes seed-variance CI, and cleans up Cloud Run Jobs.
#
# Runs detached. Logs to services/negentropic/out/round2_endgame.log
# JSON-based execution counting (no TSV-parse bug).
#
# When complete: sets "DONE" marker file + print summary.

set -uo pipefail  # no -e; we handle errors inline to avoid premature abort

PROJECT="${GCP_PROJECT}"
REGION="us-central1"
GCS_BUCKET="${GCS_BUCKET}"

REPO="${MONOREPO_ROOT}"
OUT_DIR="${REPO}/services/negentropic/out/seed_replication"
DONE_MARKER="${OUT_DIR}/ENDGAME_DONE"
mkdir -p "${OUT_DIR}/student" "${OUT_DIR}/parts"

ARMS=(gen1_continue gen1p5_continue_orpo)
SEEDS=(42 1337 2026)
PARTS=(1 2 3 4 5 6)

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

# ---------------------------------------------------------------------------
# PHASE 1: Wait for firing script to finish (if still running)
# ---------------------------------------------------------------------------
log "PHASE 1: waiting for firing script to complete"
while pgrep -f round2_fire_halves >/dev/null 2>&1; do
    fired=$(grep -c "→ fired" "${REPO}/services/negentropic/out/round2_halves_fire.log" 2>/dev/null || echo 0)
    log "  firing script still running, ${fired}/38 fired so far"
    sleep 60
done
log "  firing script complete"

# ---------------------------------------------------------------------------
# PHASE 2: Poll until all halved-chunk executions terminal
# ---------------------------------------------------------------------------
log "PHASE 2: polling halved-chunk execution status (JSON-based count)"
SETTLE=0
while [[ $SETTLE -lt 3 ]]; do
    # Pull execution JSON with timeout + retry on failure
    if ! timeout 60 gcloud run jobs executions list \
        --region=${REGION} --project=${PROJECT} \
        --filter="metadata.name~\"ni-.*p[1-6][ab]-\"" --limit=100 \
        --format=json > /tmp/halves_status.json 2>/dev/null; then
        log "  gcloud list failed, retry in 60s"
        sleep 60
        continue
    fi

    # Parse with python
    eval $(python3 <<PYEOF
import json, pathlib
try:
    ex = json.loads(pathlib.Path('/tmp/halves_status.json').read_text())
except:
    ex = []
c = {'succ':0,'fail':0,'cancel':0,'run':0}
latest_by_job = {}
for e in ex:
    s = e.get('status', {})
    name = e['metadata']['name']
    job = '-'.join(name.split('-')[:-1])
    st = 'run'
    if s.get('succeededCount'): st = 'succ'
    elif s.get('failedCount'): st = 'fail'
    elif s.get('cancelledCount'): st = 'cancel'
    # Keep latest per job
    prev = latest_by_job.get(job)
    if not prev or e.get('metadata',{}).get('creationTimestamp','') > prev[1]:
        latest_by_job[job] = (st, e.get('metadata',{}).get('creationTimestamp',''))
for job, (st, _) in latest_by_job.items():
    c[st] += 1
print(f"SUCC={c['succ']} FAIL={c['fail']} CANCEL={c['cancel']} RUN={c['run']} TOTAL={len(latest_by_job)}")
PYEOF
)
    landed=$(gsutil ls "${GCS_BUCKET}/output/student_seed_replication/" 2>/dev/null | grep -c "_part[1-6][ab]\\.jsonl$")
    log "  succ=${SUCC:-0} fail=${FAIL:-0} cancel=${CANCEL:-0} run=${RUN:-0}  chunks_landed=${landed}/38"

    # Done condition: zero running AND total >= 38
    if [[ "${RUN:-0}" == "0" ]] && [[ "${TOTAL:-0}" -ge 38 ]]; then
        SETTLE=$((SETTLE+1))
        log "  settle tick ${SETTLE}/3"
    else
        SETTLE=0
    fi

    if [[ $SETTLE -lt 3 ]]; then
        sleep 180
    fi
done
log "  all halved executions terminal. succ=${SUCC} fail=${FAIL}"

# ---------------------------------------------------------------------------
# PHASE 3: Concatenate halves + full chunks → per-arm JSONL
# ---------------------------------------------------------------------------
log "PHASE 3: concatenate halves into parts, parts into per-arm JSONL"
for arm in "${ARMS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        ARM_OUT="${OUT_DIR}/student/${arm}_s${seed}.jsonl"
        : > "${ARM_OUT}"
        for part in "${PARTS[@]}"; do
            FULL="${GCS_BUCKET}/output/student_seed_replication/${arm}_s${seed}_part${part}.jsonl"
            HA="${GCS_BUCKET}/output/student_seed_replication/${arm}_s${seed}_part${part}a.jsonl"
            HB="${GCS_BUCKET}/output/student_seed_replication/${arm}_s${seed}_part${part}b.jsonl"
            # Prefer full chunk if available, else halves a+b, else whatever we have
            if gsutil ls "${FULL}" >/dev/null 2>&1; then
                gsutil cat "${FULL}" >> "${ARM_OUT}" 2>/dev/null
            elif gsutil ls "${HA}" >/dev/null 2>&1 && gsutil ls "${HB}" >/dev/null 2>&1; then
                gsutil cat "${HA}" >> "${ARM_OUT}" 2>/dev/null
                gsutil cat "${HB}" >> "${ARM_OUT}" 2>/dev/null
            elif gsutil ls "${HA}" >/dev/null 2>&1; then
                gsutil cat "${HA}" >> "${ARM_OUT}" 2>/dev/null
                log "    WARN: missing ${arm}_s${seed}_part${part}b"
            elif gsutil ls "${HB}" >/dev/null 2>&1; then
                gsutil cat "${HB}" >> "${ARM_OUT}" 2>/dev/null
                log "    WARN: missing ${arm}_s${seed}_part${part}a"
            else
                log "    WARN: missing both halves for ${arm}_s${seed}_part${part}"
            fi
        done
        n=$(wc -l < "${ARM_OUT}")
        log "  ${arm}_s${seed}: ${n} / 953 records"
    done
done

# ---------------------------------------------------------------------------
# PHASE 4: Verifier-grounded scoring
# ---------------------------------------------------------------------------
log "PHASE 4: verifier-grounded scoring"
python3 <<PYEOF 2>&1 | tee -a "${OUT_DIR}/phase4_verifier.log"
import json, sys, pathlib, math
from collections import defaultdict
from statistics import mean, stdev
sys.path.insert(0, "${REPO}/services/negentropic/analysis")
from verifier_grounded_v2_conf953 import verify_math, verify_humaneval, verify_mmlu

CORPUS_PATH = pathlib.Path("${REPO}/services/negentropic/out/student_conf953/ood_confirmatory_953.jsonl")
corpus = {json.loads(l)["_record_id"]: json.loads(l)
          for l in CORPUS_PATH.read_text().splitlines() if l.strip()}

STU = pathlib.Path("${OUT_DIR}/student")
results = defaultdict(lambda: defaultdict(lambda: {"total": 0, "correct": 0}))
for stu_path in sorted(STU.glob("*.jsonl")):
    key = stu_path.stem
    for line in stu_path.read_text().splitlines():
        if not line.strip(): continue
        try:
            r = json.loads(line)
        except:
            continue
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

out = {k: dict(v) for k, v in results.items()}
out_path = pathlib.Path("${OUT_DIR}/verifier_seed_replication.json")
out_path.write_text(json.dumps(out, indent=2))
print(f"wrote {out_path}")
print()
print(f"{'Run':<35} {'N':<6} {'ALL':<10} {'MATH':<10} {'HumanEval+':<12} {'MMLU-Pro':<10}")
for key in sorted(out):
    d = out[key]
    n_all = d.get("ALL", {}).get("total", 0)
    def pct(b):
        t = d.get(b, {}).get("total", 0); c = d.get(b, {}).get("correct", 0)
        return f"{100*c/t:.1f}%" if t else "--"
    print(f"{key:<35} {n_all:<6} {pct('ALL'):<10} {pct('MATH'):<10} {pct('HumanEval+'):<12} {pct('MMLU-Pro'):<10}")

print()
# Seed-variance aggregate
def arm_seeds(name):
    return {int(k.rsplit("_s",1)[1]): out[k] for k in out if k.startswith(name + "_s")}
def rates(ps, b="ALL"):
    return [100 * ps[s][b]["correct"] / ps[s][b]["total"] for s in sorted(ps) if ps[s][b]["total"]]

sft = arm_seeds("gen1_continue")
orpo = arm_seeds("gen1p5_continue_orpo")
summary = {}
print(f"{'Arm':<35} {'Mean%':<10} {'Std%':<10} {'Per-seed':<30}")
for name, ps in [("Gen-1-continue SFT (fp16)", sft), ("Gen-1.5-continue-ORPO (fp16)", orpo)]:
    r = rates(ps)
    if r:
        m = mean(r); s = stdev(r) if len(r) >= 2 else 0
        print(f"{name:<35} {m:<10.2f} {s:<10.2f} {str([round(x,2) for x in r]):<30}")
        summary[name] = {"mean": round(m, 2), "std": round(s, 2), "seeds": r}

if sft and orpo and len(sft) == len(orpo) == 3:
    sft_r = rates(sft); orpo_r = rates(orpo)
    diffs = [sft_r[i] - orpo_r[i] for i in range(3)]
    m_diff = mean(diffs); sd_diff = stdev(diffs)
    se = sd_diff / math.sqrt(3)
    tcrit = 4.303  # t_{0.025, df=2}
    ci_half = tcrit * se
    print()
    print(f"fp16-matched seed-variance contrast (SFT − ORPO, paired by seed):")
    print(f"  mean diff:     {m_diff:+.2f}pp")
    print(f"  std diff:      {sd_diff:.2f}pp")
    print(f"  95% CI (t, n=3): [{m_diff - ci_half:+.2f}, {m_diff + ci_half:+.2f}]")
    crosses = m_diff - ci_half < 0 < m_diff + ci_half
    print(f"  crosses zero:  {crosses}")
    summary["fp16_matched_contrast"] = {
        "mean_diff_pp": round(m_diff, 2),
        "std_diff_pp": round(sd_diff, 2),
        "ci95_lo_pp": round(m_diff - ci_half, 2),
        "ci95_hi_pp": round(m_diff + ci_half, 2),
        "crosses_zero": crosses,
        "per_seed_diffs": diffs,
    }

pathlib.Path("${OUT_DIR}/seed_variance_summary.json").write_text(json.dumps(summary, indent=2))
print()
print(f"wrote ${OUT_DIR}/seed_variance_summary.json")
PYEOF

# ---------------------------------------------------------------------------
# PHASE 5: Cleanup Cloud Run Jobs
# ---------------------------------------------------------------------------
log "PHASE 5: cleanup Cloud Run Jobs (delete all ni-* and neg-train-* jobs)"
for prefix in ni- neg-train-; do
    timeout 60 gcloud run jobs list --region=${REGION} --project=${PROJECT} \
        --filter="metadata.name~\"^${prefix}\"" --format="value(metadata.name)" 2>/dev/null | \
    while read jn; do
        [[ -z "$jn" ]] && continue
        timeout 15 gcloud run jobs delete "$jn" --region=${REGION} --project=${PROJECT} --quiet >/dev/null 2>&1 &
    done
    wait
done
log "  cleanup complete"

# ---------------------------------------------------------------------------
# DONE
# ---------------------------------------------------------------------------
touch "${DONE_MARKER}"
log "ENDGAME COMPLETE"
echo ""
echo "=============================================================="
echo "Results at: ${OUT_DIR}/verifier_seed_replication.json"
echo "Summary at: ${OUT_DIR}/seed_variance_summary.json"
echo "Marker:     ${DONE_MARKER}"
echo "=============================================================="
