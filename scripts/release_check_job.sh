#!/usr/bin/env bash
# The release check, as one Slurm job on dgx1. Plan: ALife design/
# release-check-plan-2026-12-06.md (sha256 5ed7f991), approved by Scott on
# 7 Dec. Written 2026-12-07.
#
# Do the analysis scripts give the paper's numbers on public BEAR 0.6.1? Three
# scripts import framework code. Each runs against the paper's code (bear-dev
# tag alife-final-runs) and then against the release candidate, and each
# output is compared with the committed one. No language model. The GPU is for
# the sentence encoder of name_effect.py and the crosses, as in jobs 642 and
# 440. h5_analysis.py uses the CPU, as in jobs 58 and 922.
#
# 1. The tag. If any output differs from the committed one, the job stops
#    there, as the plan says (nothing further is read).
# 2. The release candidate, with the three options set by
#    scripts/release_settings.py. Every difference is listed by file and
#    field. The job does not stop on one.
#
# Comparisons. CSV tables and h5_summary.json byte for byte, except
# name_effect_runs.csv, whose "seconds" column is wall time and is left out
# (csv_same.py). Other JSON files by value (json_diff.py). The .txt logs carry
# times and commits and are not compared.
#
# The paths are dgx1's and are fixed here. Outputs go to results-check/ in the
# runs repo. The logs, the trees and the committed results are only read.
set -euo pipefail

RUNS=$HOME/Work/paper-behavioral-genetics-runs
FIRST=$HOME/Work/behavioral-genetics-logs-final
ALL=$HOME/Work/behavioral-genetics-logs-h3-all
TAG=$HOME/Work/bear-dev-alife
CAND=$HOME/Work/bear-release-candidate
LIST=$HOME/Work/bear-release-candidate.sha256
LIST_SHA=21fdb6b525554278f2055f1a79a190ac0037cb864691b8d16aff7e2b5183932e
FOUNDERS=$RUNS/founders/founders_reviewed.json
PY=$HOME/Work/alife-venv/bin/python
PLAN=5ed7f991
OUT=$RUNS/results-check

die() { echo "release_check_job: $*" >&2; exit 1; }
[ "$(hostname)" = spark-94a7 ] || die "this job runs on dgx1 (spark-94a7), not $(hostname)"
[ -n "${SLURM_JOB_ID:-}" ] || die "run this through Slurm"
scontrol show job "$SLURM_JOB_ID" | grep -q "plan=[^;]*$PLAN" \
    || die "this job's block does not carry the approved plan $PLAN"
[ "$(git -C "$TAG" describe --tags --exact-match)" = alife-final-runs ] \
    || die "the bear-dev worktree is not at alife-final-runs"
[ -z "$(git -C "$TAG" status --porcelain)" ] || die "the bear-dev worktree has changes"
[ "$(sha256sum "$LIST" | cut -d' ' -f1)" = "$LIST_SHA" ] || die "the candidate's hash list is not the recorded one"
(cd "$CAND" && sha256sum -c --quiet "$LIST") || die "the candidate's files do not match its hash list"
[ "$(cd "$CAND" && find . -type f | wc -l)" = "$(wc -l < "$LIST")" ] || die "the candidate holds files not in its list"
[ "$(sha256sum "$FOUNDERS" | cut -c1-8)" = 5cf25718 ] || die "the founder file is not the runs' one"
n=$(ls "$FIRST"/h3-*.json "$FIRST"/h12-*.json | wc -l)
[ "$n" = 42 ] || die "expected the 42 first-set logs in $FIRST, found $n"
n=$(ls "$ALL"/h3-*-s*.json | wc -l)
[ "$n" = 120 ] || die "expected the 120 H3 logs of seeds 1 to 30 in $ALL, found $n"
cd "$RUNS"
[ -z "$(git status --porcelain --untracked-files=no -- scripts founders results-final results-all)" ] \
    || die "the runs repo has uncommitted changes in scripts, founders or results"
[ ! -e "$OUT" ] || die "$OUT exists already"

mkdir -p "$OUT"
step() { echo "== $* started $(date -Is)"; "$@"; echo "== finished $(date -Is)"; }

run_tree() {  # $1 = tag or release, $2 = the tree
    local o="$OUT/$1" t="$2"
    step env PYTHONPATH="$t" HF_HUB_OFFLINE=1 "$PY" scripts/h5_analysis.py \
        --log-dir "$FIRST" --out "$o/h5-first"
    step env PYTHONPATH="$t" HF_HUB_OFFLINE=1 "$PY" scripts/h5_analysis.py \
        --log-dir "$ALL" --seeds $(seq 1 30) --h3-only --out "$o/h5-all"
    step env BEAR_TREE="$t" BEAR_FOUNDER_ALLELES="$FOUNDERS" HF_HUB_OFFLINE=1 "$PY" scripts/name_effect.py \
        --log-dir "$FIRST" --out "$o/name_effect"
    step env BEAR_TREE="$t" BEAR_FOUNDER_ALLELES="$FOUNDERS" HF_HUB_OFFLINE=1 "$PY" scripts/h4_crosses_rerun.py \
        --out "$o/h4" --names-from "$FIRST/h12-std-hap-s1.json" --previous "$RUNS/results-final/h4/crosses.json"
}

compare_tree() {  # $1 = tag or release. Prints every difference, returns 1 if any.
    local o="$OUT/$1" bad=0
    for pair in "h5-first results-final/h5" "h5-all results-all/h5"; do
        set -- $pair
        for f in h5_runs.csv h5_summary.json; do
            if cmp -s "$o/$1/$f" "$2/$f"; then echo "same, byte for byte: $o/$1/$f"
            else echo "DIFFERS: $o/$1/$f against $2/$f"; bad=1; fi
        done
        "$PY" scripts/json_diff.py "$2/h5_runs.json" "$o/$1/h5_runs.json" || bad=1
    done
    local ne=results-final/name_effect_r1
    "$PY" scripts/csv_same.py "$ne/name_effect_runs.csv" "$o/name_effect/name_effect_runs.csv" --ignore seconds || bad=1
    "$PY" scripts/json_diff.py "$ne/name_effect.json" "$o/name_effect/name_effect.json" || bad=1
    local n_per=0
    for f in "$ne"/per_run/*.json; do
        n_per=$((n_per + 1))
        "$PY" scripts/json_diff.py "$f" "$o/name_effect/per_run/$(basename "$f")" --max 10 > "$o/per_run_diff.tmp" \
            || { cat "$o/per_run_diff.tmp"; bad=1; }
    done
    rm -f "$o/per_run_diff.tmp"
    echo "name_effect per_run: $n_per files compared"
    for f in crosses.json pairs_names.json; do
        "$PY" scripts/json_diff.py "results-final/h4-rerun/$f" "$o/h4/$f" || bad=1
    done
    return $bad
}

{
    echo "Slurm job ${SLURM_JOB_ID}, plan $PLAN"
    echo "runs repo $(git log --oneline -1)"
    echo "tag $(git -C "$TAG" log --oneline -1)"
    echo "candidate list $LIST_SHA, $(wc -l < "$LIST") files, all match"
    echo "started $(date -Is)"

    echo "=== 1. The tag"
    run_tree tag "$TAG"
    echo "=== 1. The tag against the committed outputs"
    if compare_tree tag; then
        echo "TAG: every output equals the committed one"
    else
        echo "TAG: an output differs from the committed one. The plan says nothing further is read, so the job stops."
        exit 2
    fi

    echo "=== 2. The release candidate"
    run_tree release "$CAND"
    echo "=== 2. The release against the committed outputs"
    if compare_tree release; then
        echo "RELEASE: every output equals the committed one"
    else
        echo "RELEASE: the differences are listed above, by file and field"
    fi
    echo "finished $(date -Is)"
} 2>&1 | tee "$OUT/release_check.txt"
exit "${PIPESTATUS[0]}"
