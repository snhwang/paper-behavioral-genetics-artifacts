#!/usr/bin/env bash
# The final analyses for the ALife resubmission, in the README's order, then
# the planned tests (final-runs plan d641daad, amendment 1 00ed5534) and the
# H4 controlled crosses. One Slurm job on dgx1 (amendment 1: everything that
# embeds text runs on dgx1). No language model is used. Written 2026-11-15.
#
# Needs: RUNS, BEAR_TREE, PY, LOG_DIR, BEAR_FOUNDER_ALLELES. Writes
# $RUNS/results-final/. Stops at the first failing step.
set -euo pipefail
: "${RUNS:?}" "${BEAR_TREE:?}" "${PY:?}" "${LOG_DIR:?}" "${BEAR_FOUNDER_ALLELES:?}"

[ "$(git -C "$BEAR_TREE" describe --tags --exact-match)" = alife-final-runs ] \
    || { echo "bear-dev worktree is not at alife-final-runs" >&2; exit 1; }

R="$RUNS/results-final"
mkdir -p "$R/h4"
cd "$RUNS/scripts"
step() { echo "== $* started $(date -Is)"; "$@"; echo "== finished $(date -Is)"; }

step "$PY" h3_analysis.py   --log-dir "$LOG_DIR" --out "$R/h3"
step "$PY" h3_by_marker.py  --log-dir "$LOG_DIR" --out "$R/h3"
step "$PY" h12_analysis.py  --log-dir "$LOG_DIR" --out "$R/h12"
step "$PY" h12_explore.py   --log-dir "$LOG_DIR" --out "$R/h12"
step env PYTHONPATH="$BEAR_TREE" HF_HUB_OFFLINE=1 "$PY" h5_analysis.py --log-dir "$LOG_DIR" --out "$R/h5"
step "$PY" known_answer.py  --log-dir "$LOG_DIR" --out "$R/known_answer"
step "$PY" a2_danger_share.py --log-dir "$LOG_DIR" --out "$R/h12"
step "$PY" planned_tests.py --results "$R" --out "$R/planned"

echo "== H4 crosses started $(date -Is)"
cd "$BEAR_TREE"
PYTHONPATH=. HF_HUB_OFFLINE=1 "$PY" examples/evolutionary_ecosystem/analysis/crosses.py \
    --n-f2 200 --out "$R/h4/crosses.json" | tee "$R/h4/crosses.txt"
echo "== H4 crosses finished $(date -Is)"
echo "all final analyses finished $(date -Is)"
