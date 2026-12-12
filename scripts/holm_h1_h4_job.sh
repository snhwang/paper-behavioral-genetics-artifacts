#!/usr/bin/env bash
# Holm across the named tests of H1 to H4, as one Slurm job on dgx1. Plan: ALife
# design/holm-h1-h4-plan-2026-12-11.md (sha256 38978a5c), approved by Scott on
# 11 Dec 2026 ("Holm plan approved"). Written 2026-12-11.
#
# The design record names "Holm across the H1 to H4 family". The first set's
# analysis (job 58, on this host) applied Holm only within H1's three
# behaviors. This job reads the 18 raw p values of the named tests from three
# committed outputs, checks their sha256, and adjusts them with the first
# set's holm(). No model, no GPU, no log. Output: results-final/holm_h1_h4/.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
RUNS=$HOME/Work/paper-behavioral-genetics-runs
PY=$HOME/Work/alife-venv/bin/python
OUT=$RUNS/results-final/holm_h1_h4
PLAN=38978a5c
die() { echo "holm_h1_h4_job: $*" >&2; exit 1; }
cd "$RUNS"
[ "$(hostname)" = spark-94a7 ] || die "this job runs on dgx1 (spark-94a7), not $(hostname)"
[ -n "${SLURM_JOB_ID:-}" ] || die "run this through Slurm"
scontrol show job "$SLURM_JOB_ID" | grep -q "plan=[^;]*$PLAN" \
    || die "this job's block does not carry the approved plan $PLAN"
[ -z "$(git status --porcelain --untracked-files=no -- scripts results-final)" ] \
    || die "the runs repo has uncommitted changes in scripts or results-final"
[ ! -e "$OUT" ] || die "$OUT exists already"
echo "Slurm job ${SLURM_JOB_ID}, plan $PLAN"
echo "runs repo $(git log --oneline -1)"
echo "started $(date -Is)"
"$PY" scripts/holm_h1_h4.py "$RUNS" "$OUT"
echo "finished $(date -Is)"
