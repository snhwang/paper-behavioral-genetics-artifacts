#!/usr/bin/env bash
# The analysis job of amendment 4 (final-runs plan, the H3 replication set), as
# one Slurm job on dgx1. No language model and no GPU. The sentence encoder for
# h5_analysis.py runs on the CPU, as in the final analyses. Written 2026-11-28,
# after both blocks ended (jobs 752 and 753) and before any replication log was
# read.
#
# In order, stopping at the first failure:
# 1. The seed options. h3_by_marker.py and h5_analysis.py, run with their
#    defaults on the first set's logs, must give the first set's per-run tables
#    (results-final, runs 8294b82) value for value. The CSV tables and the
#    summaries are compared byte for byte. h5_runs.json is compared by value
#    with same_json.py, because the key order of its per-run dictionaries
#    changes between processes (test job 814, 28 Nov).
# 2. The check on sameness. Every replication log's metadata must equal the
#    first set's log of its cell in every field but the seed.
# 3. The replication set, seeds 7 to 30. The README's per-run measures
#    (h3_analysis.py, h3_by_marker.py, h5_analysis.py), then
#    replication_tests.py, the two Holm families R3 and R5.
# 4. All 30 seeds. The same measures, then replication_tests.py --set all,
#    which gives estimates and intervals with no p value.
#
# The paths are dgx1's and are fixed here, so that nothing the submitting shell
# exports can change them. Outputs go to results-rep/ and results-all/ in the
# runs repo. The logs are only read. Seeds 1 to 30 are put together as links
# in a new folder.
set -euo pipefail

RUNS=$HOME/Work/paper-behavioral-genetics-runs
FIRST=$HOME/Work/behavioral-genetics-logs-final
REP=$HOME/Work/behavioral-genetics-logs-rep
ALL=$HOME/Work/behavioral-genetics-logs-h3-all
BEAR_TREE=$HOME/Work/bear-dev-alife
PY=$HOME/Work/alife-venv/bin/python
PLAN=7042afe8

die() { echo "h3_replication_analysis_job: $*" >&2; exit 1; }
[ "$(hostname)" = spark-94a7 ] || die "this job runs on dgx1 (spark-94a7), not $(hostname)"
[ -n "${SLURM_JOB_ID:-}" ] || die "run this through Slurm"
scontrol show job "$SLURM_JOB_ID" | grep -q "plan=[^;]*$PLAN" \
    || die "this job's block does not carry the approved plan $PLAN"
[ "$(git -C "$BEAR_TREE" describe --tags --exact-match)" = alife-final-runs ] \
    || die "bear-dev worktree is not at alife-final-runs"
n=$(ls "$FIRST"/h3-*.json | wc -l)
[ "$n" = 24 ] || die "expected the first set's 24 H3 logs in $FIRST, found $n"
n=$(ls "$REP"/h3-*-s*.json | wc -l)
[ "$n" = 96 ] || die "expected 96 replication logs in $REP, found $n"
grep -q "runs not sound: 0" "$REP/h3.block-a.txt" || die "block a is not complete"
grep -q "runs not sound: 0" "$REP/h3.block-b.txt" || die "block b is not complete"
cd "$RUNS"
[ -z "$(git status --porcelain --untracked-files=no -- scripts results-final)" ] \
    || die "the runs repo has uncommitted changes in scripts or results-final"
[ ! -e results-rep ] && [ ! -e results-all ] || die "results-rep or results-all exists already"
pgrep -f "[e]volutionary_ecosystem/run.py" > /dev/null && die "sims are running on dgx1"

mkdir -p results-rep results-all
H5ENV=(env PYTHONPATH="$BEAR_TREE" HF_HUB_OFFLINE=1)
step() { echo "== $* started $(date -Is)"; "$@"; echo "== finished $(date -Is)"; }
{
    echo "Slurm job ${SLURM_JOB_ID}, plan $PLAN"
    echo "runs repo $(git log --oneline -1)"
    echo "bear-dev $(git -C "$BEAR_TREE" log --oneline -1)"
    echo "started $(date -Is)"

    echo "=== 1. The seed options reproduce the first set"
    V=results-rep/verify
    step "$PY" scripts/h3_by_marker.py --log-dir "$FIRST" --out "$V/h3"
    step "${H5ENV[@]}" "$PY" scripts/h5_analysis.py --log-dir "$FIRST" --out "$V/h5"
    for f in h3/h3_by_marker_runs.csv h3/h3_by_marker_summary.json h5/h5_runs.csv h5/h5_summary.json; do
        cmp "$V/$f" "results-final/$f" || die "$f differs from results-final, so the seed option changed a measure"
        echo "same as results-final, byte for byte: $f"
    done
    "$PY" scripts/same_json.py "$V/h5/h5_runs.json" results-final/h5/h5_runs.json \
        || die "h5_runs.json differs from results-final in value, so the seed option changed a measure"

    echo "=== 2. The check on sameness"
    step "$PY" scripts/replication_sameness.py --first "$FIRST" --rep "$REP" --seeds 7-30 \
        --out results-rep/sameness.json

    echo "=== 3. The replication set, seeds 7 to 30"
    S=$(seq -s ' ' 7 30)
    step "$PY" scripts/h3_analysis.py --log-dir "$REP" --seeds $S --out results-rep/h3
    step "$PY" scripts/h3_by_marker.py --log-dir "$REP" --seeds $S --out results-rep/h3
    step "${H5ENV[@]}" "$PY" scripts/h5_analysis.py --log-dir "$REP" --seeds $S --h3-only --out results-rep/h5
    step "$PY" scripts/replication_tests.py --results results-rep --seeds 7-30 --out results-rep/replication

    echo "=== 4. All 30 seeds"
    mkdir -p "$ALL"
    ln -sf "$FIRST"/h3-*.json "$ALL"/
    ln -sf "$REP"/h3-*-s*.json "$ALL"/
    n=$(ls "$ALL"/h3-*.json | wc -l)
    [ "$n" = 120 ] || die "expected 120 logs in $ALL, found $n"
    S=$(seq -s ' ' 1 30)
    step "$PY" scripts/h3_analysis.py --log-dir "$ALL" --seeds $S --out results-all/h3
    step "$PY" scripts/h3_by_marker.py --log-dir "$ALL" --seeds $S --out results-all/h3
    step "${H5ENV[@]}" "$PY" scripts/h5_analysis.py --log-dir "$ALL" --seeds $S --h3-only --out results-all/h5
    step "$PY" scripts/replication_tests.py --results results-all --seeds 1-30 --set all --out results-all/replication

    echo "finished $(date -Is)"
} 2>&1 | tee results-rep/analysis.txt
exit "${PIPESTATUS[0]}"
