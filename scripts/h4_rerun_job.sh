#!/usr/bin/env bash
# The H4 rerun of amendment 2 to the final-runs plan, as one Slurm job on dgx1.
# It runs scripts/h4_crosses_rerun.py with the approved settings: 200 F2, seed
# 20261003, background seed 0, 20 run names from h12-std-hap-s1, template
# defaults off. No language model. Written 2026-11-21.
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

OUT=$RUNS/results-final/h4-rerun
mkdir -p "$OUT"
cd "$RUNS"
{
    echo "runs repo $(git log --oneline -1)"
    echo "bear-dev $(git -C "$BEAR_TREE" log --oneline -1)"
    echo "started $(date -Is)"
    "$PY" scripts/h4_crosses_rerun.py --out "$OUT" \
        --names-from "$LOGS/h12-std-hap-s1.json" \
        --previous "$RUNS/results-final/h4/crosses.json"
    echo "finished $(date -Is)"
} 2>&1 | tee "$OUT/crosses.txt"
