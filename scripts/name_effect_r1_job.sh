#!/usr/bin/env bash
# Amendment 3, revision 1, to the final-runs plan, as one Slurm job on dgx1: what the names
# embedded with the genes change in the common-garden assay, for every creature
# of the 42 final runs. It runs scripts/name_effect.py. No language model, and
# nothing is drawn at random. Written 2026-11-23. It replaces name_effect_job.sh
# (job 582), whose rebuild did not set physiology as the runs did. The output of
# job 582 stays in results-final/name_effect as the record of what ran.
#
# The paths are dgx1's and are fixed here, so that nothing the submitting shell
# exports (the job page runs in the workstation's WSL) can change them.
set -euo pipefail

RUNS=$HOME/Work/paper-behavioral-genetics-runs
LOGS=$HOME/Work/behavioral-genetics-logs-final
PY=$HOME/Work/alife-venv/bin/python
export BEAR_TREE=$HOME/Work/bear-dev-alife
export BEAR_FOUNDER_ALLELES=$RUNS/founders/founders_reviewed.json
export HF_HUB_OFFLINE=1

[ "$(hostname)" = spark-94a7 ] || { echo "this job runs on dgx1 (spark-94a7), not $(hostname)" >&2; exit 1; }
[ "$(git -C "$BEAR_TREE" describe --tags --exact-match)" = alife-final-runs ] \
    || { echo "bear-dev worktree is not at alife-final-runs" >&2; exit 1; }
[ -z "$(git -C "$BEAR_TREE" status --porcelain)" ] \
    || { echo "bear-dev worktree has changes" >&2; exit 1; }
n=$(ls "$LOGS"/h3-*.json "$LOGS"/h12-*.json | wc -l)
[ "$n" = 42 ] || { echo "expected the 42 final logs in $LOGS, found $n" >&2; exit 1; }

OUT=$RUNS/results-final/name_effect_r1
mkdir -p "$OUT"
cd "$RUNS"
{
    echo "runs repo $(git log --oneline -1)"
    echo "bear-dev $(git -C "$BEAR_TREE" log --oneline -1)"
    echo "started $(date -Is)"
    "$PY" scripts/name_effect.py --log-dir "$LOGS" --out "$OUT"
    echo "finished $(date -Is)"
} 2>&1 | tee "$OUT/name_effect.txt"
