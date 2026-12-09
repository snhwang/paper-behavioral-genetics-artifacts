#!/usr/bin/env bash
# Amendment 4 to the final-runs plan: the replication set for H3, as Slurm jobs
# on dgx1. It runs the H3 campaign driver (scripts/h3_production.sh, unchanged
# since 263efea) on new seeds, with the settings, code, founders, model server
# and parallelism of the first set (Slurm job 34, seeds 1 to 6). Written
# 2026-11-26.
#
# Usage: bash scripts/h3_replication_job.sh a     seeds 7 to 18
#        bash scripts/h3_replication_job.sh b     seeds 19 to 30
#
# Everything the runs depend on is fixed here, so that nothing the submitting
# shell exports (the job page runs in the workstation's WSL) can change it. The
# checks below stop the job before any run starts if the code, the founders,
# the Python packages or the model server are not what the first set used.
#
# To stop a block, create $LOG_DIR/h3.stop: no further run starts, and the
# driver waits for the running ones. Do not scancel, which kills running sims.
set -euo pipefail

case "${1:-}" in
    a) SEEDS="7 8 9 10 11 12 13 14 15 16 17 18" ;;
    b) SEEDS="19 20 21 22 23 24 25 26 27 28 29 30" ;;
    *) echo "usage: $0 a|b" >&2; exit 2 ;;
esac
BLOCK=$1

# No setting of the simulator may come from the submitting shell.
for v in $(compgen -e | grep -E '^(BEAR_|ALLOW_|RUN_SIM$|MAX_PARALLEL$|STAGGER$|ONLY_ARMS$|BATCHES$)' || true); do
    unset "$v"
done

export RUNS=$HOME/Work/paper-behavioral-genetics-runs
export BEAR_TREE=$HOME/Work/bear-dev-alife
export PY=$HOME/Work/alife-venv/bin/python
export BEAR_FOUNDER_ALLELES=$RUNS/founders/founders_reviewed.json
export LOG_DIR=$HOME/Work/behavioral-genetics-logs-rep
export BASE_URL=http://192.168.1.177:8000/v1
export MODEL=Qwen3.8-27B-Spark-unsloth
export MODEL_HOST=spark-3627
export MODEL_CONTAINER=qwen38_solo
export SEEDS

FOUNDERS_SHA=5cf25718c8ac5dbc16a64c4842da34b474a884faecfee47e9d3ca83d70347edc
IMAGE=lmsysorg/sglang@sha256:b1259f3ea3275f66237c498ea388919729018bc9f01c3d638391e06e2cf3f469
MODEL_REV=f0b7c9e722f5565102fff8481c99e4d86ae099c7
DRAFT_REV=bd7a934213c47a9e7ef69eef36bb3325f47fd1f1
PINNED=263efea

die() { echo "h3_replication_job: $*" >&2; exit 1; }

[ "$(hostname)" = spark-94a7 ] || die "this job runs on dgx1 (spark-94a7), not $(hostname)"

# Added 2026-11-26 after job 749. That job was entered from a withdrawn block
# (the first draft's plan hash) while another model lane was busy on dgx1. Its
# sims ran out of GPU memory at startup, and a loaded host is not what
# amendment 4 allows. Two checks now stop such a job before any run starts.
# 1. The job must carry the approved plan, amendment 4 as Scott approved it.
PLAN=7042afe8
[ -n "${SLURM_JOB_ID:-}" ] || die "run this through Slurm, from a job block made for amendment 4 ($PLAN)"
scontrol show job "$SLURM_JOB_ID" | grep -q "plan=[^;]*$PLAN" \
    || die "this job's block does not carry the approved plan $PLAN. Use the current block from the results register"
# 2. Nothing else may be using dgx1's GPU. The sims are paced by the wall clock,
#    so the host must be as idle as it was for job 34.
others=$(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader 2>/dev/null || true)
[ -z "$others" ] || die "dgx1's GPU is in use by another process, so the host is not idle: $(echo "$others" | tr '\n' ' ')"
[ "$(git -C "$BEAR_TREE" describe --tags --exact-match)" = alife-final-runs ] \
    || die "bear-dev worktree is not at alife-final-runs"
[ -z "$(git -C "$BEAR_TREE" status --porcelain)" ] || die "bear-dev worktree has changes"
cd "$RUNS"
git diff --quiet "$PINNED" -- scripts/h3_production.sh scripts/run_sim.sh scripts/manifest.py \
    || die "the drivers differ from $PINNED"
[ -z "$(git status --porcelain --untracked-files=no -- scripts founders)" ] \
    || die "the runs repo has uncommitted changes in scripts or founders"
[ "$(sha256sum "$BEAR_FOUNDER_ALLELES" | cut -d' ' -f1)" = "$FOUNDERS_SHA" ] \
    || die "the founder file is not the one the first set used"
"$(dirname "$PY")/pip" freeze 2>/dev/null | diff -q - "$HOME/Work/alife-venv-freeze.txt" > /dev/null \
    || die "the venv's packages differ from the freeze of 13 Nov"

mkdir -p "$LOG_DIR"
STATE="$LOG_DIR/server-block-$BLOCK-job-${SLURM_JOB_ID:-none}.json"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$MODEL_HOST" "docker inspect $MODEL_CONTAINER" > "$STATE" \
    || die "cannot read the model server's container on $MODEL_HOST"
grep -q "\"$IMAGE\"" "$STATE" || die "the model server's image is not $IMAGE"
grep -q "\"$MODEL_REV\"" "$STATE" || die "the model revision is not $MODEL_REV"
grep -q "\"$DRAFT_REV\"" "$STATE" || die "the draft model revision is not $DRAFT_REV"
curl -s -m 10 "$BASE_URL/models" | grep -q "\"$MODEL\"" || die "the model server does not list $MODEL"

{
    echo "block $BLOCK, seeds $SEEDS, Slurm job ${SLURM_JOB_ID:-none}"
    echo "runs repo $(git log --oneline -1)"
    echo "bear-dev $(git -C "$BEAR_TREE" log --oneline -1)"
    echo "server state in $STATE"
    echo "started $(date -Is)"
} | tee "$LOG_DIR/h3.block-$BLOCK.txt"

bash scripts/h3_production.sh > "$LOG_DIR/h3.driver.block-$BLOCK.log" 2>&1 || true

# A block is complete when each of its 48 runs left a log that reached its tick
# limit with no failed breeding, which is the driver's own rule.
missing=0
for s in $SEEDS; do
    for cell in conserve-pred conserve-nopred interpret-pred interpret-nopred; do
        name="h3-$cell-s$s"
        if [ ! -s "$LOG_DIR/$name.json" ] \
                || ! grep -q "Tick limit .* reached" "$LOG_DIR/$name.stdout" 2>/dev/null \
                || grep -q "Breeding failed" "$LOG_DIR/$name.stdout" 2>/dev/null; then
            echo "not sound: $name" | tee -a "$LOG_DIR/h3.block-$BLOCK.txt"
            missing=$((missing + 1))
        fi
    done
done
echo "finished $(date -Is), runs not sound: $missing" | tee -a "$LOG_DIR/h3.block-$BLOCK.txt"
[ "$missing" -eq 0 ]
