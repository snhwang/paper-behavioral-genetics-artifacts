#!/usr/bin/env bash
# A live run of the rerun's setup on BEAR 0.6.2, served to the viewer for Scott
# to record his screen and for Figure 2's stills (plan:
# paper-behavioral-genetics-ALife/design/live-capture-plan-2026-12-15.md).
# Illustration only. It is not one of the 180 runs, writes no manifest line,
# and nothing from it is reported as a result. Written 2026-12-15 from
# live_viewer_job.sh (10 Dec, job 1959), which ran the earlier build.
#
# Usage (through Slurm, on dgx1): bash scripts/live_viewer_rerun_job.sh
#
# The command is h3-conserve-pred-s1's, read from runs/manifest-rerun.jsonl,
# with three changes: no --ticks (so the app serves its viewer and runs until
# the job ends), --seed 43 (used by no rerun run: H3 1 to 30, H1 1 to 18,
# B 31 to 42), and
# --host 127.0.0.1 --port 8003 --output <log>. Scott views it through an ssh
# tunnel from the workstation: ssh -N -L 8003:127.0.0.1:8003 dgx1, then
# http://localhost:8003 in his browser.
#
# The checks are the rerun's (scripts/rerun_job.sh): the code, the founders,
# the Python packages, the model server, and the rerun's explicit settings must
# be what the 180 runs used, and dgx1's GPU must be free. dgx2's qwen38_solo
# serves the ALife window until 17 Dec 11:00 (model-server).
set -euo pipefail

for v in $(compgen -e | grep -E '^(BEAR_|ALLOW_|RUN_SIM$)' || true); do
    unset "$v"
done

RUNS=$HOME/Work/paper-behavioral-genetics-runs
BEAR_TREE=$HOME/Work/bear-rerun
BEAR_TAG=v0.6.2
BEAR_COMMIT=d0b6fd5fafb792ae3452587533e95d20b4e876fa
EXPLICIT="--predator-situation current --names-in-match off --assay-health reset --retrieval current"
PY=$HOME/Work/alife-venv/bin/python
OUT_DIR=$HOME/Work/alife-scratch/live-viewer-rerun
MODEL_HOST=spark-3627
MODEL_CONTAINER=qwen38_solo
SEED=43
PORT=8003

FOUNDERS_SHA=5cf25718c8ac5dbc16a64c4842da34b474a884faecfee47e9d3ca83d70347edc
IMAGE=lmsysorg/sglang@sha256:b1259f3ea3275f66237c498ea388919729018bc9f01c3d638391e06e2cf3f469
MODEL_REV=f0b7c9e722f5565102fff8481c99e4d86ae099c7
DRAFT_REV=bd7a934213c47a9e7ef69eef36bb3325f47fd1f1

die() { echo "live_viewer_job: $*" >&2; exit 1; }

[ "$(hostname)" = spark-94a7 ] || die "this job runs on dgx1 (spark-94a7), not $(hostname)"
[ -n "${SLURM_JOB_ID:-}" ] || die "run this through Slurm"
[ "$(git -C "$BEAR_TREE" rev-parse HEAD)" = "$BEAR_COMMIT" ] || die "$BEAR_TREE is not at $BEAR_COMMIT"
[ "$(git -C "$BEAR_TREE" describe --tags --exact-match)" = "$BEAR_TAG" ] || die "$BEAR_TREE is not at the tag $BEAR_TAG"
[ -z "$(git -C "$BEAR_TREE" status --porcelain)" ] || die "$BEAR_TREE has changes"
cd "$RUNS"
[ -z "$(git status --porcelain --untracked-files=no -- scripts founders)" ] \
    || die "the runs repo has uncommitted changes in scripts or founders"
others=$(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader 2>/dev/null || true)
[ -z "$others" ] || die "dgx1's GPU is in use: $(echo "$others" | tr '\n' ' ')"
"$(dirname "$PY")/pip" freeze 2>/dev/null | diff -q - "$HOME/Work/alife-venv-freeze.txt" > /dev/null \
    || die "the venv's packages differ from the freeze of 13 Nov"
if ss -ltn 2>/dev/null | grep -q ":$PORT "; then die "port $PORT is in use on dgx1"; fi

# The stored command and environment of the rerun's h3-conserve-pred-s1 on spark-94a7.
mkdir -p "$OUT_DIR"
OUT=$OUT_DIR/h3-conserve-pred-s$SEED-live-job-$SLURM_JOB_ID.json
"$PY" - "$RUNS/runs/manifest-rerun.jsonl" "$OUT_DIR/args-job-$SLURM_JOB_ID.json" "$SEED" <<'EOF'
import json, sys
src, dst, seed = sys.argv[1], sys.argv[2], sys.argv[3]
rows = [json.loads(l) for l in open(src)]
r = [x for x in rows if x["name"] == "h3-conserve-pred-s1" and x["host"] == "spark-94a7"]
assert len(r) == 1, len(r)
a = list(r[0]["run_args"])
i = a.index("--ticks"); del a[i:i + 2]
i = a.index("--seed"); a[i + 1] = seed
json.dump({"run_args": a, "env": r[0]["env"]}, open(dst, "w"), indent=1)
EOF
mapfile -t ARGS < <("$PY" -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["run_args"]))' "$OUT_DIR/args-job-$SLURM_JOB_ID.json")
eval "$("$PY" -c 'import json,shlex,sys; print("\n".join(f"export {k}={shlex.quote(v)}" for k, v in json.load(open(sys.argv[1]))["env"].items()))' "$OUT_DIR/args-job-$SLURM_JOB_ID.json")"
[ "$BEAR_TREE" = "$HOME/Work/bear-rerun" ] || die "the stored BEAR_TREE is $BEAR_TREE"
[ "$BEAR_MARKER_MODE" = conserve ] || die "the stored marker mode is $BEAR_MARKER_MODE"
[ "$(sha256sum "$BEAR_FOUNDER_ALLELES" | cut -d' ' -f1)" = "$FOUNDERS_SHA" ] \
    || die "the founder file is not the one the rerun used"
"$PY" -c 'import json,sys
a = json.load(open(sys.argv[1]))["run_args"]; e = sys.argv[2].split()
bad = [f for f, v in zip(e[::2], e[1::2]) if f not in a or a[a.index(f) + 1] != v]
sys.exit(1 if bad else 0)' "$OUT_DIR/args-job-$SLURM_JOB_ID.json" "$EXPLICIT" \
    || die "the stored command does not carry the rerun's settings: $EXPLICIT"

# The model server must be the reported runs' build.
STATE=$OUT_DIR/server-job-$SLURM_JOB_ID.json
ssh -o BatchMode=yes -o ConnectTimeout=10 "$MODEL_HOST" "docker inspect $MODEL_CONTAINER" > "$STATE" \
    || die "cannot read the model server's container on $MODEL_HOST"
grep -q "\"$IMAGE\"" "$STATE" || die "the model server's image is not $IMAGE"
grep -q "\"$MODEL_REV\"" "$STATE" || die "the model revision is not $MODEL_REV"
grep -q "\"$DRAFT_REV\"" "$STATE" || die "the draft model revision is not $DRAFT_REV"
BASE_URL=$(printf '%s\n' "${ARGS[@]}" | grep -A1 -x -- '--base-url' | tail -1)
MODEL=$(printf '%s\n' "${ARGS[@]}" | grep -A1 -x -- '--model' | tail -1)
curl -s -m 10 "$BASE_URL/models" | grep -q "\"$MODEL\"" || die "the model server does not list $MODEL"

{
    echo "Slurm job $SLURM_JOB_ID, seed $SEED, port $PORT"
    echo "runs repo $(git log --oneline -1)"
    echo "BEAR $BEAR_TAG $(git -C "$BEAR_TREE" log --oneline -1)"
    echo "GPU driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null || echo unknown), kernel $(uname -r)"
    echo "server state in $STATE"
    echo "GPU processes before start: $(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader 2>/dev/null | tr '\n' ' ')"
    echo "command: run.py --host 127.0.0.1 --port $PORT --output $OUT ${ARGS[*]}"
    echo "started $(date -Is)"
} | tee "$OUT_DIR/live-job-$SLURM_JOB_ID.txt"

# The run serves the viewer for at most 75 minutes, founders included, and then
# stops. Reaching that limit is the normal end. Scott can end it sooner with
# scancel, since no reported number depends on it. The viewer's Restart button
# starts another setup, so the recording and stills end before it is pressed.
cd "$BEAR_TREE"
rc=0
PYTHONPATH="$BEAR_TREE" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
    timeout --signal=INT --kill-after=60 75m \
    "$PY" examples/evolutionary_ecosystem/run.py --host 127.0.0.1 --port "$PORT" \
    --output "$OUT" "${ARGS[@]}" || rc=$?
echo "finished $(date -Is), exit $rc" | tee -a "$OUT_DIR/live-job-$SLURM_JOB_ID.txt"
[ "$rc" -eq 0 ] || [ "$rc" -eq 124 ]
