#!/usr/bin/env bash
# The ALife rerun: every campaign of the paper again on BEAR 0.6.2, with no
# names in the match (paper repo design/rerun-plan-2026-12-12.md, revision 1,
# sha256 f1538010…, approved by Scott on 13 Dec 2026, and its amendment 1,
# sha256 b0c7eea0…). One Slurm job on dgx1 per campaign. Written 2026-12-13.
#
# Usage: bash scripts/rerun_job.sh <campaign>
#   smoke   not a paper run: seed 1 of every H3 cell and of the standard haploid
#           and diploid arms, 2,000 ticks, then scripts/rerun_smoke_check.py
#   h12     H1 and H1b: standard haploid and standard diploid, seeds 1 to 18,
#           two seeds a batch, so four runs at a time
#   h3a     H3, the four cells, seeds 1 to 15, three runs at a time
#   h3b     H3, the four cells, seeds 16 to 30, three runs at a time
#   h2b     H2 in configuration B: expression by situation and fixed
#           description, haploid, seeds 31 to 42, four runs at a time
#
# Everything the runs depend on is fixed here, so nothing the submitting shell
# exports can change it. The checks stop the job before any run starts if the
# plan is not approved, if the code, founders, packages or model server are not
# as the plan fixes them, or if the job's folders are not the rerun's own
# (amendment 1, part B).
#
# To stop, create the campaign's stop file in its log folder (h12.stop or
# h3.stop): no further run starts, and the driver waits for the running ones.
# Do not scancel, which kills running sims.
set -euo pipefail

CAMPAIGN=${1:?usage: rerun_job.sh smoke|h12|h3a|h3b|h2b}

for v in $(compgen -e | grep -E '^(BEAR_|ALLOW_|RUN_SIM$|MAX_PARALLEL$|STAGGER$|ONLY_ARMS$|BATCHES$|SEEDS$|EXTRA_ARGS$|MANIFEST$|LOG_DIR$)' || true); do
    unset "$v"
done

export RUNS=$HOME/Work/paper-behavioral-genetics-runs
export BEAR_TREE=$HOME/Work/bear-rerun
export PY=$HOME/Work/alife-venv/bin/python
export BASE_URL=http://192.168.1.177:8000/v1
export MODEL=Qwen3.8-27B-Spark-unsloth
export MODEL_HOST=spark-3627
export MODEL_CONTAINER=qwen38_solo
export STAGGER=60
ROOT=$HOME/Work/behavioral-genetics-logs-rerun
EXPLICIT="--predator-situation current --names-in-match off --assay-health reset --retrieval current"

BEAR_TAG=v0.6.2
BEAR_COMMIT=d0b6fd5fafb792ae3452587533e95d20b4e876fa
ORIGINAL_SHA=5cf25718c8ac5dbc16a64c4842da34b474a884faecfee47e9d3ca83d70347edc
B_SHA=e91ba2432df3be7abeb625f0ea31681394c5193ce5d94cef8ba4eaf8b854997f
IMAGE=lmsysorg/sglang@sha256:b1259f3ea3275f66237c498ea388919729018bc9f01c3d638391e06e2cf3f469
MODEL_REV=f0b7c9e722f5565102fff8481c99e4d86ae099c7
DRAFT_REV=bd7a934213c47a9e7ef69eef36bb3325f47fd1f1

die() { echo "rerun_job ($CAMPAIGN): $*" >&2; exit 1; }

case "$CAMPAIGN" in
    smoke)
        export LOG_DIR=$ROOT/smoke MANIFEST=$RUNS/runs/manifest-rerun-smoke.jsonl
        export BEAR_FOUNDER_ALLELES=$RUNS/founders/founders_reviewed.json FOUNDERS_SHA=$ORIGINAL_SHA
        export EXTRA_ARGS="$EXPLICIT --ticks 2000"
        NAMES="h3-conserve-pred-s1 h3-conserve-nopred-s1 h3-interpret-pred-s1 h3-interpret-nopred-s1 h12-std-hap-s1 h12-std-dip-s1" ;;
    h12)
        export LOG_DIR=$ROOT/h12 MANIFEST=$RUNS/runs/manifest-rerun.jsonl
        export BEAR_FOUNDER_ALLELES=$RUNS/founders/founders_reviewed.json FOUNDERS_SHA=$ORIGINAL_SHA
        export EXTRA_ARGS="$EXPLICIT" ONLY_ARMS="std-hap std-dip"
        export BATCHES="1,2 3,4 5,6 7,8 9,10 11,12 13,14 15,16 17,18"
        NAMES=$(for s in $(seq 1 18); do echo "h12-std-hap-s$s h12-std-dip-s$s"; done) ;;
    h3a|h3b)
        export LOG_DIR=$ROOT/h3 MANIFEST=$RUNS/runs/manifest-rerun.jsonl
        export BEAR_FOUNDER_ALLELES=$RUNS/founders/founders_reviewed.json FOUNDERS_SHA=$ORIGINAL_SHA
        export EXTRA_ARGS="$EXPLICIT" MAX_PARALLEL=3
        if [ "$CAMPAIGN" = h3a ]; then export SEEDS="$(seq -s ' ' 1 15)"; else export SEEDS="$(seq -s ' ' 16 30)"; fi
        NAMES=$(for s in $SEEDS; do for c in conserve-pred conserve-nopred interpret-pred interpret-nopred; do echo "h3-$c-s$s"; done; done) ;;
    h2b)
        export LOG_DIR=$ROOT/h2b MANIFEST=$RUNS/runs/manifest-rerun.jsonl
        export BEAR_FOUNDER_ALLELES=$RUNS/founders/founders_B.json FOUNDERS_SHA=$B_SHA
        export EXTRA_ARGS="$EXPLICIT" ONLY_ARMS="std-hap fixed-hap"
        export BATCHES="31,32 33,34 35,36 37,38 39,40 41,42"
        NAMES=$(for s in $(seq 31 42); do echo "h12-std-hap-s$s h12-fixed-hap-s$s"; done) ;;
    *) die "unknown campaign $CAMPAIGN" ;;
esac

[ "$(hostname)" = spark-94a7 ] || die "this job runs on dgx1 (spark-94a7), not $(hostname)"
cd "$RUNS"

# 1. The plan is approved, and the job's block carries it.
[ -s scripts/rerun_plan.txt ] || die "scripts/rerun_plan.txt is missing"
PLAN=$(head -1 scripts/rerun_plan.txt | tr -d '[:space:]')
[ -n "${SLURM_JOB_ID:-}" ] || die "run this through Slurm, with plan=$PLAN in the job block"
scontrol show job "$SLURM_JOB_ID" | grep -q "plan=[^;]*$PLAN" \
    || die "this job's block does not carry the approved plan $PLAN"
# 2. Nothing else on dgx1's GPU. The sims are paced by the wall clock.
others=$(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader 2>/dev/null || true)
[ -z "$others" ] || die "dgx1's GPU is in use: $(echo "$others" | tr '\n' ' ')"
# 3. The code, drivers, founders and packages.
[ "$(git -C "$BEAR_TREE" rev-parse HEAD)" = "$BEAR_COMMIT" ] || die "$BEAR_TREE is not at $BEAR_COMMIT"
[ "$(git -C "$BEAR_TREE" describe --tags --exact-match)" = "$BEAR_TAG" ] || die "$BEAR_TREE is not at the tag $BEAR_TAG"
[ -z "$(git -C "$BEAR_TREE" status --porcelain)" ] || die "$BEAR_TREE has changes"
[ -z "$(git status --porcelain --untracked-files=no -- scripts founders)" ] \
    || die "the runs repo has uncommitted changes in scripts or founders"
[ "$(sha256sum "$BEAR_FOUNDER_ALLELES" | cut -d' ' -f1)" = "$FOUNDERS_SHA" ] \
    || die "the founder file $BEAR_FOUNDER_ALLELES is not $FOUNDERS_SHA"
"$(dirname "$PY")/pip" freeze 2>/dev/null | diff -q - "$HOME/Work/alife-venv-freeze.txt" > /dev/null \
    || die "the venv's packages differ from the freeze of 13 Nov"
# 4. The rerun's own folders (amendment 1, part B), and no log of this job yet.
case "$LOG_DIR" in "$ROOT"/*) ;; *) die "$LOG_DIR is not under $ROOT" ;; esac
case "$MANIFEST" in "$RUNS"/runs/manifest-rerun*.jsonl) ;; *) die "$MANIFEST is not a rerun manifest" ;; esac
mkdir -p "$LOG_DIR"
for n in $NAMES; do
    [ ! -e "$LOG_DIR/$n.json" ] || die "$LOG_DIR already holds $n.json. Move it aside and tell Scott first"
done
# 5. The model server, as the paper's runs used it.
STATE="$LOG_DIR/server-job-$SLURM_JOB_ID.json"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$MODEL_HOST" "docker inspect $MODEL_CONTAINER" > "$STATE" \
    || die "cannot read the model server's container on $MODEL_HOST"
grep -q "\"$IMAGE\"" "$STATE" || die "the model server's image is not $IMAGE"
grep -q "\"$MODEL_REV\"" "$STATE" || die "the model revision is not $MODEL_REV"
grep -q "\"$DRAFT_REV\"" "$STATE" || die "the draft model revision is not $DRAFT_REV"
curl -s -m 10 "$BASE_URL/models" | grep -q "\"$MODEL\"" || die "the model server does not list $MODEL"

{
    echo "rerun plan $PLAN, campaign $CAMPAIGN, Slurm job $SLURM_JOB_ID"
    echo "runs repo $(git log --oneline -1)"
    echo "BEAR $BEAR_TAG $(git -C "$BEAR_TREE" log --oneline -1)"
    echo "founder file $BEAR_FOUNDER_ALLELES ($FOUNDERS_SHA)"
    echo "log folder $LOG_DIR, manifest $MANIFEST"
    echo "extra run arguments: $EXTRA_ARGS"
    echo "GPU driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null || echo unknown), kernel $(uname -r)"
    echo "server state in $STATE"
    echo "started $(date -Is)"
} | tee "$LOG_DIR/$CAMPAIGN.job.txt"

case "$CAMPAIGN" in
    smoke)
        SEEDS=1 MAX_PARALLEL=3 bash scripts/h3_production.sh > "$LOG_DIR/h3.driver.log" 2>&1 || true
        ONLY_ARMS="std-hap std-dip" BATCHES=1 bash scripts/h12_production.sh > "$LOG_DIR/h12.driver.log" 2>&1 || true ;;
    h12|h2b) bash scripts/h12_production.sh > "$LOG_DIR/$CAMPAIGN.driver.log" 2>&1 || true ;;
    h3a|h3b) bash scripts/h3_production.sh > "$LOG_DIR/$CAMPAIGN.driver.log" 2>&1 || true ;;
esac

# The job is complete when each of its runs left a log that reached its tick
# limit with no failed breeding, the drivers' own rule.
missing=0
for n in $NAMES; do
    if [ ! -s "$LOG_DIR/$n.json" ] \
            || ! grep -q "Tick limit .* reached" "$LOG_DIR/$n.stdout" 2>/dev/null \
            || grep -q "Breeding failed" "$LOG_DIR/$n.stdout" 2>/dev/null; then
        echo "not sound: $n" | tee -a "$LOG_DIR/$CAMPAIGN.job.txt"
        missing=$((missing + 1))
    fi
done
echo "finished $(date -Is), runs not sound: $missing" | tee -a "$LOG_DIR/$CAMPAIGN.job.txt"

if [ "$CAMPAIGN" = smoke ]; then
    ( cd "$BEAR_TREE" && PYTHONPATH="$BEAR_TREE" HF_HUB_OFFLINE=1 "$PY" "$RUNS/scripts/rerun_smoke_check.py" \
        --tree "$BEAR_TREE" --log-dir "$LOG_DIR" --manifest "$MANIFEST" \
        --paper-log-dir "$HOME/Work/behavioral-genetics-logs-final" ) 2>&1 | tee "$LOG_DIR/smoke_check.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] && [ "$missing" -eq 0 ]
else
    [ "$missing" -eq 0 ]
fi
