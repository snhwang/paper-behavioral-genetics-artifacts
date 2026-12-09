#!/usr/bin/env bash
# Amendment 5 to the final-runs plan, as one Slurm job on dgx1: seeds as the unit
# where runs share founders (part C), and the direction of mutation by rate and
# by form (part D). It reads the 42 final logs and the per-run tables in
# results-final. No language model, no GPU, nothing drawn at random. Written
# 2026-11-26.
#
# The paths are dgx1's and are fixed here, so that nothing the submitting shell
# exports (the job page runs in the workstation's WSL) can change them.
set -euo pipefail

RUNS=$HOME/Work/paper-behavioral-genetics-runs
LOGS=$HOME/Work/behavioral-genetics-logs-final
PY=$HOME/Work/alife-venv/bin/python

die() { echo "amendment5_job: $*" >&2; exit 1; }
[ "$(hostname)" = spark-94a7 ] || die "this job runs on dgx1 (spark-94a7), not $(hostname)"
n=$(ls "$LOGS"/h3-*.json "$LOGS"/h12-*.json | wc -l)
[ "$n" = 42 ] || die "expected the 42 final logs in $LOGS, found $n"
m=$(ls "$LOGS"/h3-interpret-*.json | wc -l)
[ "$m" = 12 ] || die "expected 12 interpret logs, found $m"
cd "$RUNS"
[ -z "$(git status --porcelain --untracked-files=no -- scripts results-final)" ] \
    || die "the runs repo has uncommitted changes in scripts or results-final"
# The sims of the replication set must not share the host with anything.
pgrep -f "[e]volutionary_ecosystem/run.py" > /dev/null && die "sims are running on dgx1. This job waits until they are done"

OUT_C=$RUNS/results-final/cluster_intervals
OUT_D=$RUNS/results-final/mutation_direction
mkdir -p "$OUT_C" "$OUT_D"
{
    echo "Slurm job ${SLURM_JOB_ID:-none}"
    echo "runs repo $(git log --oneline -1)"
    echo "started $(date -Is)"
    "$PY" scripts/cluster_intervals.py --self-test
    echo "== part C"
    "$PY" scripts/cluster_intervals.py --results "$RUNS/results-final" --out "$OUT_C"
    echo "== part D"
    "$PY" scripts/mutation_direction.py --log-dir "$LOGS" --out "$OUT_D"
    echo "finished $(date -Is)"
} 2>&1 | tee "$RUNS/results-final/amendment5.txt"
