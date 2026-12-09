#!/usr/bin/env bash
# The job of amendment 7 (configuration B in the runs table), as one Slurm job
# on dgx1. No language model and no GPU. Written 2026-12-08, before any of B's
# generations, births, deaths, or populations were computed.
#
# In order, stopping at the first failure:
# 1. The known answer. run_table.py --set first on the first set's 42 logs
#    must give results-final/runs/run_table.json, every value equal.
# 2. B. run_table.py --set b on the 24 logs of job 1816, into
#    results-h2b/runs/.
#
# The paths are dgx1's and are fixed here. The logs are only read.
set -euo pipefail

RUNS=$HOME/Work/paper-behavioral-genetics-runs
FIRST=$HOME/Work/behavioral-genetics-logs-final
LOGS=$HOME/Work/behavioral-genetics-logs-h2b
PY=$HOME/Work/alife-venv/bin/python

die() { echo "h2b_run_table_job: $*" >&2; exit 1; }
[ "$(hostname)" = spark-94a7 ] || die "this job runs on dgx1 (spark-94a7), not $(hostname)"
cd "$RUNS"
[ -s scripts/h2b_rt_plan.txt ] || die "amendment 7 is not approved yet (scripts/h2b_rt_plan.txt is missing)"
PLAN=$(tr -d '[:space:]' < scripts/h2b_rt_plan.txt)
[ -n "${SLURM_JOB_ID:-}" ] || die "run this through Slurm"
scontrol show job "$SLURM_JOB_ID" | grep -q "plan=[^;]*$PLAN" \
    || die "this job's block does not carry the approved plan $PLAN"
n=$(ls "$FIRST"/h3-*-s*.json "$FIRST"/h12-*-s*.json | wc -l)
[ "$n" = 42 ] || die "expected the first set's 42 logs in $FIRST, found $n"
n=$(ls "$LOGS"/h12-*-s*.json | wc -l)
[ "$n" = 24 ] || die "expected 24 configuration B logs in $LOGS, found $n"
[ -z "$(git status --porcelain --untracked-files=no -- scripts results-final)" ] \
    || die "the runs repo has uncommitted changes in scripts or results-final"
[ ! -e results-h2b/runs ] || die "results-h2b/runs exists already"

mkdir -p results-h2b/runs
step() { echo "== $* started $(date -Is)"; "$@"; echo "== finished $(date -Is)"; }
{
    echo "Slurm job ${SLURM_JOB_ID}, plan $PLAN"
    echo "runs repo $(git log --oneline -1)"
    echo "started $(date -Is)"

    echo "=== 1. The known answer: the first set's 42 logs"
    step "$PY" scripts/run_table.py --set first --log-dir "$FIRST" --out results-h2b/runs/known-answer
    "$PY" - <<'EOF'
import json, sys
a = json.load(open("results-h2b/runs/known-answer/run_table.json", encoding="utf-8"))
b = json.load(open("results-final/runs/run_table.json", encoding="utf-8"))
if a != b:
    print("known answer: MISMATCH with results-final/runs/run_table.json")
    sys.exit(1)
print("known answer: every value equals results-final/runs/run_table.json")
EOF

    echo "=== 2. Configuration B, seeds 31 to 42"
    step "$PY" scripts/run_table.py --set b --log-dir "$LOGS" --out results-h2b/runs

    echo "finished $(date -Is)"
} 2>&1 | tee results-h2b/runs/run_table_job.txt
exit "${PIPESTATUS[0]}"
