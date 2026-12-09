#!/usr/bin/env bash
# The numbers with no script, as one Slurm job on dgx1. Plan: ALife design/
# untraced-numbers-plan-2026-12-09.md (sha256 66340df5), approved by Scott on
# 9 Dec ("1. run it"). Written 2026-12-09.
#
# Four groups of reported numbers had no script in this repo. This job makes
# them. No language model and no GPU. The sentence encoder runs on the CPU.
#
# 1. founder_counts.py. The founder alleles that can act, by locus, in the
#    original founder file and in B (Section 4.3, Table 7). At the tag, then on
#    the release candidate with the three options. The two outputs must agree,
#    and each is compared with the paper's counts inside the script.
# 2. founder_misregulation.py. The founders' misregulation (Table 11's caption,
#    Section 5.7). At the tag, then on the release candidate. The two outputs
#    must agree.
# 3. run_facts.py. Section 5.1's facts about the 162 runs, from the manifest
#    and the logs. Once.
# 4. power.py, the planning script of amendment 6 (Section 5.4), rerun on its
#    copied inputs in planning/h2-configuration-B/. Its output must equal
#    planning/h2-configuration-B/out/power_B6.json.
#
# A difference does not stop the job. Every one is listed, and the plan says
# what the paper does with it. Outputs go to results-check/founders,
# results-check/run-facts and results-check/planning in this repo. The logs,
# the trees and the committed files are only read.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
RUNS=$HOME/Work/paper-behavioral-genetics-runs
WORK=$HOME/Work
TAG=$HOME/Work/bear-dev-alife
CAND=$HOME/Work/bear-release-candidate
LIST=$HOME/Work/bear-release-candidate.sha256
LIST_SHA=21fdb6b525554278f2055f1a79a190ac0037cb864691b8d16aff7e2b5183932e
FOUNDERS_A=$RUNS/founders/founders_reviewed.json
FOUNDERS_B=$RUNS/founders/founders_B.json
PLANNING=$RUNS/planning/h2-configuration-B
PY=$HOME/Work/alife-venv/bin/python
OUT=$RUNS/results-check
die() { echo "untraced_job: $*" >&2; exit 1; }
cd "$RUNS"
[ -s scripts/untraced_plan.txt ] || die "scripts/untraced_plan.txt is missing"
PLAN=$(tr -d '[:space:]' < scripts/untraced_plan.txt)
[ "$(hostname)" = spark-94a7 ] || die "this job runs on dgx1 (spark-94a7), not $(hostname)"
[ -n "${SLURM_JOB_ID:-}" ] || die "run this through Slurm"
scontrol show job "$SLURM_JOB_ID" | grep -q "plan=[^;]*$PLAN" \
    || die "this job's block does not carry the approved plan $PLAN"
[ "$(git -C "$TAG" describe --tags --exact-match)" = alife-final-runs ] \
    || die "the bear-dev worktree is not at alife-final-runs"
[ -z "$(git -C "$TAG" status --porcelain)" ] || die "the bear-dev worktree has changes"
[ "$(sha256sum "$LIST" | cut -d' ' -f1)" = "$LIST_SHA" ] || die "the candidate's hash list is not the recorded one"
(cd "$CAND" && sha256sum -c --quiet "$LIST") || die "the candidate's files do not match its hash list"
# Python's bytecode caches are not part of the release. The release check (job
# 1714) left some in the candidate, so they are set aside here, and this job
# writes none (PYTHONDONTWRITEBYTECODE).
[ "$(cd "$CAND" && find . -type f ! -path '*/__pycache__/*.pyc' | wc -l)" = "$(wc -l < "$LIST")" ] \
    || die "the candidate holds files not in its list (bytecode caches aside)"
[ "$(sha256sum "$FOUNDERS_A" | cut -c1-8)" = 5cf25718 ] || die "the original founder file is not the runs' one"
[ "$(sha256sum "$FOUNDERS_B" | cut -c1-8)" = e91ba243 ] || die "B's founder file is not the runs' one"
[ -z "$(git status --porcelain --untracked-files=no -- scripts founders planning release runs)" ] \
    || die "the runs repo has uncommitted changes in scripts, founders, planning, release or runs"
for d in founders run-facts planning; do
    [ ! -e "$OUT/$d" ] || die "$OUT/$d exists already"
done
mkdir -p "$OUT/founders/release" "$OUT/run-facts" "$OUT/planning"
step() { echo "== $* started $(date -Is)"; "$@"; echo "== finished $(date -Is)"; }
same() {  # $1 = label, $2 and $3 = the two JSON files. Prints the result, returns 1 if they differ.
    if "$PY" scripts/json_diff.py "$2" "$3"; then echo "AGREE: $1"; else echo "DIFFER: $1"; return 1; fi
}
{
    bad=0
    echo "Slurm job ${SLURM_JOB_ID}, plan $PLAN"
    echo "runs repo $(git log --oneline -1)"
    echo "tag $(git -C "$TAG" log --oneline -1)"
    echo "candidate list $LIST_SHA, $(wc -l < "$LIST") files, all match"
    echo "started $(date -Is)"
    echo "=== 1. Founder counts"
    step env HF_HUB_OFFLINE=1 "$PY" scripts/founder_counts.py "$TAG" "$FOUNDERS_A" "$FOUNDERS_B" \
        "$OUT/founders/founder_counts.json"
    step env HF_HUB_OFFLINE=1 "$PY" scripts/founder_counts.py "$CAND" "$FOUNDERS_A" "$FOUNDERS_B" \
        "$OUT/founders/release/founder_counts.json"
    same "founder counts, tag and release" "$OUT/founders/founder_counts.json" \
        "$OUT/founders/release/founder_counts.json" || bad=1
    "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); a=d["against_paper"]
print("PAPER:", "the counts match the paper" if all(v["all_match"] for v in a.values()) else "a count differs from the paper", a)' \
        "$OUT/founders/founder_counts.json"
    echo "=== 2. Founder misregulation"
    step env HF_HUB_OFFLINE=1 "$PY" scripts/founder_misregulation.py "$TAG" "$FOUNDERS_A" \
        "$OUT/founders/founder_misregulation.json"
    step env HF_HUB_OFFLINE=1 "$PY" scripts/founder_misregulation.py "$CAND" "$FOUNDERS_A" \
        "$OUT/founders/release/founder_misregulation.json"
    same "founder misregulation, tag and release" "$OUT/founders/founder_misregulation.json" \
        "$OUT/founders/release/founder_misregulation.json" || bad=1
    echo "=== 3. Run facts"
    step "$PY" scripts/run_facts.py "$RUNS" "$WORK" "$OUT/run-facts/run_facts.json"
    "$PY" -c 'import json,sys; print("RUN FACTS:", "every check passes" if json.load(open(sys.argv[1]))["all_checks_pass"] else "a check fails, see above")' \
        "$OUT/run-facts/run_facts.json"
    echo "=== 4. power.py rerun"
    (cd "$PLANNING" && step "$PY" power.py out/measure_B6.json.gz founders_h2_seeds1-6.json "$FOUNDERS_A" \
        b_draft_v6.json out/h2_by_check_first_set.json "$OUT/planning/power_B6.json")
    same "power.py rerun and power_B6.json" "$PLANNING/out/power_B6.json" "$OUT/planning/power_B6.json" || bad=1
    if [ "$bad" = 0 ]; then echo "ALL AGREE: tag and release, and power.py's rerun"
    else echo "A COMPARISON DIFFERS: see the DIFFER lines above"; fi
    echo "finished $(date -Is)"
} 2>&1 | tee "$OUT/untraced.txt"
exit "${PIPESTATUS[0]}"
