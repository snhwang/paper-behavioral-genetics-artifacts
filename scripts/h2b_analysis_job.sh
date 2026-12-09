#!/usr/bin/env bash
# The analysis job of amendment 6 (final-runs plan, H2 in configuration B), as
# one Slurm job on dgx1. No language model and no GPU. Written 2026-12-07,
# before any configuration B run exists.
#
# In order, stopping at the first failure:
# 1. The known answer. h2b_analysis.py --known-answer on the first set's 12 H2
#    logs must give every per-run value in results-final/h12.
# 2. The check on sameness, then the analysis (h2b_analysis.py): every B log's
#    metadata must equal the first set's log of its arm in every field but the
#    seed, the founder file and the physiology the founder file sets. Only
#    then are H2's two named tests and A2 computed.
#
# The paths are dgx1's and are fixed here. Outputs go to results-h2b/ in the
# runs repo. The logs are only read.
set -euo pipefail

RUNS=$HOME/Work/paper-behavioral-genetics-runs
FIRST=$HOME/Work/behavioral-genetics-logs-final
LOGS=$HOME/Work/behavioral-genetics-logs-h2b
PY=$HOME/Work/alife-venv/bin/python

die() { echo "h2b_analysis_job: $*" >&2; exit 1; }
[ "$(hostname)" = spark-94a7 ] || die "this job runs on dgx1 (spark-94a7), not $(hostname)"
cd "$RUNS"
[ -s scripts/h2b_plan.txt ] || die "amendment 6 is not approved yet (scripts/h2b_plan.txt is missing)"
PLAN=$(tr -d '[:space:]' < scripts/h2b_plan.txt)
[ -n "${SLURM_JOB_ID:-}" ] || die "run this through Slurm"
scontrol show job "$SLURM_JOB_ID" | grep -q "plan=[^;]*$PLAN" \
    || die "this job's block does not carry the approved plan $PLAN"
n=$(ls "$FIRST"/h12-std-hap-s*.json "$FIRST"/h12-fixed-hap-s*.json | wc -l)
[ "$n" = 12 ] || die "expected the first set's 12 H2 logs in $FIRST, found $n"
n=$(ls "$LOGS"/h12-*-s*.json | wc -l)
[ "$n" = 24 ] || die "expected 24 configuration B logs in $LOGS, found $n"
grep -q "runs not sound: 0" "$LOGS/h2b.job.txt" || die "the runs job is not complete"
[ -z "$(git status --porcelain --untracked-files=no -- scripts founders results-final)" ] \
    || die "the runs repo has uncommitted changes in scripts, founders or results-final"
[ ! -e results-h2b ] || die "results-h2b exists already"
pgrep -f "[e]volutionary_ecosystem/run.py" > /dev/null && die "sims are running on dgx1"

mkdir -p results-h2b
step() { echo "== $* started $(date -Is)"; "$@"; echo "== finished $(date -Is)"; }
{
    echo "Slurm job ${SLURM_JOB_ID}, plan $PLAN"
    echo "runs repo $(git log --oneline -1)"
    echo "started $(date -Is)"

    echo "=== 1. The known answer: the first set's H2 logs"
    step "$PY" scripts/h2b_analysis.py --known-answer --logs "$FIRST" --out results-h2b/known-answer

    echo "=== 2. Sameness, then H2 and A2 in configuration B, seeds 31 to 42"
    step "$PY" scripts/h2b_analysis.py --first "$FIRST" --logs "$LOGS" --seeds 31-42 --out results-h2b

    echo "finished $(date -Is)"
} 2>&1 | tee results-h2b/analysis.txt
exit "${PIPESTATUS[0]}"
