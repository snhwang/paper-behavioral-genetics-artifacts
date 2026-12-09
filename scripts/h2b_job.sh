#!/usr/bin/env bash
# Amendment 6 to the final-runs plan: H2 in configuration B, as one Slurm job on
# dgx1. It runs the H1/H2 campaign driver (scripts/h12_production.sh, unchanged
# since 263efea) for the two H2 arms (expression by situation and fixed
# description, haploid) on seeds 31 to 42, with configuration B's founder file
# and the code, settings and model server of the first set (Slurm job 34).
# Two seeds a batch, so four runs at a time, both arms in every batch.
# Written 2026-12-07.
#
# Usage: bash scripts/h2b_job.sh
#
# Everything the runs depend on is fixed here, so that nothing the submitting
# shell exports can change it. The checks below stop the job before any run
# starts if the code, the founders, the Python packages or the model server are
# not as amendment 6 fixes them, or if amendment 6 is not yet approved.
#
# To stop, create $LOG_DIR/h12.stop: no further batch starts, and the driver
# waits for the running runs. Do not scancel, which kills running sims.
set -euo pipefail

# No setting of the simulator may come from the submitting shell.
for v in $(compgen -e | grep -E '^(BEAR_|ALLOW_|RUN_SIM$|MAX_PARALLEL$|STAGGER$|ONLY_ARMS$|BATCHES$)' || true); do
    unset "$v"
done

export RUNS=$HOME/Work/paper-behavioral-genetics-runs
export BEAR_TREE=$HOME/Work/bear-dev-alife
export PY=$HOME/Work/alife-venv/bin/python
export BEAR_FOUNDER_ALLELES=$RUNS/founders/founders_B.json
export LOG_DIR=$HOME/Work/behavioral-genetics-logs-h2b
export BASE_URL=http://192.168.1.177:8000/v1
export MODEL=Qwen3.8-27B-Spark-unsloth
export MODEL_HOST=spark-3627
export MODEL_CONTAINER=qwen38_solo
export ONLY_ARMS="std-hap fixed-hap"
export BATCHES="31,32 33,34 35,36 37,38 39,40 41,42"
SEEDS="31 32 33 34 35 36 37 38 39 40 41 42"

FOUNDERS_SHA=e91ba2432df3be7abeb625f0ea31681394c5193ce5d94cef8ba4eaf8b854997f
IMAGE=lmsysorg/sglang@sha256:b1259f3ea3275f66237c498ea388919729018bc9f01c3d638391e06e2cf3f469
MODEL_REV=f0b7c9e722f5565102fff8481c99e4d86ae099c7
DRAFT_REV=bd7a934213c47a9e7ef69eef36bb3325f47fd1f1
PINNED=263efea

die() { echo "h2b_job: $*" >&2; exit 1; }

[ "$(hostname)" = spark-94a7 ] || die "this job runs on dgx1 (spark-94a7), not $(hostname)"
cd "$RUNS"

# 1. Amendment 6 must be approved. Its sha256 prefix is committed to
#    scripts/h2b_plan.txt only after Scott approves it, and the job's comment
#    must carry it.
[ -s scripts/h2b_plan.txt ] || die "amendment 6 is not approved yet (scripts/h2b_plan.txt is missing)"
PLAN=$(tr -d '[:space:]' < scripts/h2b_plan.txt)
[ -n "${SLURM_JOB_ID:-}" ] || die "run this through Slurm, from the job block made for amendment 6 ($PLAN)"
scontrol show job "$SLURM_JOB_ID" | grep -q "plan=[^;]*$PLAN" \
    || die "this job's block does not carry the approved plan $PLAN. Use the block in the results register"
# 2. Nothing else may be using dgx1's GPU. The sims are paced by the wall clock,
#    so the host must be as idle as it was for job 34.
others=$(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader 2>/dev/null || true)
[ -z "$others" ] || die "dgx1's GPU is in use by another process, so the host is not idle: $(echo "$others" | tr '\n' ' ')"
# 3. The code, drivers, founders and packages.
[ "$(git -C "$BEAR_TREE" describe --tags --exact-match)" = alife-final-runs ] \
    || die "bear-dev worktree is not at alife-final-runs"
[ -z "$(git -C "$BEAR_TREE" status --porcelain)" ] || die "bear-dev worktree has changes"
git diff --quiet "$PINNED" -- scripts/h12_production.sh scripts/run_sim.sh scripts/manifest.py \
    || die "the drivers differ from $PINNED"
[ -z "$(git status --porcelain --untracked-files=no -- scripts founders)" ] \
    || die "the runs repo has uncommitted changes in scripts or founders"
[ "$(sha256sum "$BEAR_FOUNDER_ALLELES" | cut -d' ' -f1)" = "$FOUNDERS_SHA" ] \
    || die "the founder file is not configuration B ($FOUNDERS_SHA)"
"$(dirname "$PY")/pip" freeze 2>/dev/null | diff -q - "$HOME/Work/alife-venv-freeze.txt" > /dev/null \
    || die "the venv's packages differ from the freeze of 13 Nov"
# 4. A new log folder, so no earlier log is touched or reused.
if [ -d "$LOG_DIR" ] && ls "$LOG_DIR"/h12-*.json > /dev/null 2>&1; then
    die "$LOG_DIR already holds H2 logs. Move them aside and tell Scott before starting again"
fi
mkdir -p "$LOG_DIR"

# 5. The model server, as the first set used it.
STATE="$LOG_DIR/server-job-${SLURM_JOB_ID:-none}.json"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$MODEL_HOST" "docker inspect $MODEL_CONTAINER" > "$STATE" \
    || die "cannot read the model server's container on $MODEL_HOST"
grep -q "\"$IMAGE\"" "$STATE" || die "the model server's image is not $IMAGE"
grep -q "\"$MODEL_REV\"" "$STATE" || die "the model revision is not $MODEL_REV"
grep -q "\"$DRAFT_REV\"" "$STATE" || die "the draft model revision is not $DRAFT_REV"
curl -s -m 10 "$BASE_URL/models" | grep -q "\"$MODEL\"" || die "the model server does not list $MODEL"

{
    echo "amendment 6 ($PLAN), H2 in configuration B, seeds $SEEDS, Slurm job ${SLURM_JOB_ID:-none}"
    echo "runs repo $(git log --oneline -1)"
    echo "bear-dev $(git -C "$BEAR_TREE" log --oneline -1)"
    echo "founder file $BEAR_FOUNDER_ALLELES ($FOUNDERS_SHA)"
    echo "GPU driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null || echo unknown), kernel $(uname -r)"
    echo "server state in $STATE"
    echo "started $(date -Is)"
} | tee "$LOG_DIR/h2b.job.txt"

bash scripts/h12_production.sh > "$LOG_DIR/h12.driver.log" 2>&1 || true

# The job is complete when each of its 24 runs left a log that reached its tick
# limit with no failed breeding, which is the driver's own rule.
missing=0
for s in $SEEDS; do
    for arm in std-hap fixed-hap; do
        name="h12-$arm-s$s"
        if [ ! -s "$LOG_DIR/$name.json" ] \
                || ! grep -q "Tick limit .* reached" "$LOG_DIR/$name.stdout" 2>/dev/null \
                || grep -q "Breeding failed" "$LOG_DIR/$name.stdout" 2>/dev/null; then
            echo "not sound: $name" | tee -a "$LOG_DIR/h2b.job.txt"
            missing=$((missing + 1))
        fi
    done
done
echo "finished $(date -Is), runs not sound: $missing" | tee -a "$LOG_DIR/h2b.job.txt"
[ "$missing" -eq 0 ]
