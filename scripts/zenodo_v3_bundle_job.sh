#!/usr/bin/env bash
# Version 3 of the Zenodo logs record (10.5281/zenodo.21151213), bundled as one
# Slurm job on dgx1. CPU only, no GPU, no language model. Written 2026-12-08 at
# Scott's word: "Yes prepare the logs for the new version."
#
# scripts/zenodo_v3_bundle.py checks the 162 logs of release/zenodo-v3-logs.tsv
# against their sizes and sha256, stops with exit 3 if any log or manifest line
# holds an email address, then makes one archive per set, reads each back, and
# writes the manifest lines, the list, the sums and the README. The logs are
# only read. The bundle goes to ~/Work/alife-zenodo-v3, and Scott uploads it.
set -euo pipefail

RUNS=$HOME/Work/paper-behavioral-genetics-runs
OUT=$HOME/Work/alife-zenodo-v3
PY=$HOME/Work/alife-venv/bin/python

die() { echo "zenodo_v3_bundle_job: $*" >&2; exit 1; }
[ "$(hostname)" = spark-94a7 ] || die "this job runs on dgx1 (spark-94a7), not $(hostname)"
[ -n "${SLURM_JOB_ID:-}" ] || die "run this through Slurm"
cd "$RUNS"
[ -z "$(git status --porcelain --untracked-files=no -- release scripts runs)" ] \
    || die "the runs repo has uncommitted changes in release, scripts or runs"
[ ! -e "$OUT" ] || die "$OUT exists already"

REPORT=$HOME/Work/alife-scratch/zenodo-v3-bundle-$SLURM_JOB_ID.txt
mkdir -p "$(dirname "$REPORT")"
{
    echo "Slurm job $SLURM_JOB_ID, zenodo v3 bundle"
    echo "runs repo $(git log --oneline -1)"
    echo "started $(date -Is)"
    "$PY" -I scripts/zenodo_v3_bundle.py
    echo "finished $(date -Is)"
} 2>&1 | tee "$REPORT"
exit "${PIPESTATUS[0]}"
