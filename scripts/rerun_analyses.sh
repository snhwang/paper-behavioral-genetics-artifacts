#!/usr/bin/env bash
# The analyses of the ALife rerun on BEAR 0.6.2 (paper repo
# design/rerun-plan-2026-12-12.md, sha256 f1538010…, and its amendments), as one
# Slurm job on dgx1 after the four campaigns. CPU only, no language model.
# Written 2026-12-13.
#
# It reads only the rerun's logs (~/Work/behavioral-genetics-logs-rerun: h12/,
# h3/ and h2b/) and runs/manifest-rerun.jsonl, and writes only
# results-rerun/ in the runs repo. Each script is the paper's, with the options
# the rerun needs (paper repo design/rerun-seeds-and-analysis-inputs-2026-12-13.md
# lists them), plus h4_crosses_062.py and rerun_tests.py, written for the
# rerun. Not run, as the plan says: the founder-only jobs, planned_tests.py
# and replication_tests.py (rerun_tests.py has the one family), the name
# effect, and parts B and C of the H4 rerun.
#
# Usage: bash scripts/rerun_analyses.sh   (through Slurm, plan= in the block)
set -euo pipefail

RUNS=$HOME/Work/paper-behavioral-genetics-runs
WORK=$HOME/Work
ROOT=$WORK/behavioral-genetics-logs-rerun
OUT=$RUNS/results-rerun
PY=$HOME/Work/alife-venv/bin/python
export BEAR_TREE=$HOME/Work/bear-rerun
export BEAR_FOUNDER_ALLELES=$RUNS/founders/founders_reviewed.json
export HF_HUB_OFFLINE=1
BEAR_TAG=v0.6.2
BEAR_COMMIT=d0b6fd5fafb792ae3452587533e95d20b4e876fa
ORIGINAL_SHA=5cf25718c8ac5dbc16a64c4842da34b474a884faecfee47e9d3ca83d70347edc

die() { echo "rerun_analyses: $*" >&2; exit 1; }
step() { echo "== $* started $(date -Is)"; "$@"; echo "== finished $(date -Is)"; }

cd "$RUNS"
# 1. The approved plan, on dgx1, through Slurm.
[ "$(hostname)" = spark-94a7 ] || die "this job runs on dgx1 (spark-94a7), not $(hostname)"
PLAN=$(head -1 scripts/rerun_plan.txt | tr -d '[:space:]')
[ -n "${SLURM_JOB_ID:-}" ] || die "run this through Slurm, with plan=$PLAN in the job block"
scontrol show job "$SLURM_JOB_ID" | grep -q "plan=[^;]*$PLAN" \
    || die "this job's block does not carry the approved plan $PLAN"
# 2. The code, the founders and the packages, as the runs had them.
[ "$(git -C "$BEAR_TREE" rev-parse HEAD)" = "$BEAR_COMMIT" ] || die "$BEAR_TREE is not at $BEAR_COMMIT"
[ "$(git -C "$BEAR_TREE" describe --tags --exact-match)" = "$BEAR_TAG" ] || die "$BEAR_TREE is not at $BEAR_TAG"
[ -z "$(git -C "$BEAR_TREE" status --porcelain)" ] || die "$BEAR_TREE has changes"
[ -z "$(git status --porcelain --untracked-files=no -- scripts founders)" ] \
    || die "the runs repo has uncommitted changes in scripts or founders"
[ "$(sha256sum "$BEAR_FOUNDER_ALLELES" | cut -d' ' -f1)" = "$ORIGINAL_SHA" ] \
    || die "the founder file is not $ORIGINAL_SHA"
"$(dirname "$PY")/pip" freeze 2>/dev/null | diff -q - "$HOME/Work/alife-venv-freeze.txt" > /dev/null \
    || die "the venv's packages differ from the freeze of 13 Nov"
pgrep -f "[e]volutionary_ecosystem/run.py" > /dev/null && die "sims are running on dgx1"
# 3. The rerun's logs, complete, and only those.
count() { ls "$ROOT/$1"/$2 2>/dev/null | wc -l; }
[ "$(count h12 'h12-*-s*.json')" = 36 ] || die "expected 36 logs in $ROOT/h12, found $(count h12 'h12-*-s*.json')"
[ "$(count h3 'h3-*-s*.json')" = 120 ] || die "expected 120 logs in $ROOT/h3, found $(count h3 'h3-*-s*.json')"
[ "$(count h2b 'h12-*-s*.json')" = 24 ] || die "expected 24 logs in $ROOT/h2b, found $(count h2b 'h12-*-s*.json')"
for j in h12/h12 h3/h3a h3/h3b h2b/h2b; do
    grep -q "runs not sound: 0$" "$ROOT/$j.job.txt" || die "the campaign record $ROOT/$j.job.txt does not end complete"
done
for f in "$ROOT"/h12/h12-*-s*.json "$ROOT"/h3/h3-*-s*.json "$ROOT"/h2b/h12-*-s*.json; do
    m=$(head -c 12000 "$f" | tr -d ' \n')
    for kv in '"names_in_match":"off"' '"retrieval":"current"' '"predator_situation":"current"' '"assay_health":"reset"'; do
        case "$m" in *"$kv"*) ;; *) die "$f does not record $kv in its metadata" ;; esac
    done
done
[ ! -e "$OUT" ] || die "$OUT exists. Move it aside and tell Scott first"
mkdir -p "$OUT"

# known_answer.py reads the H3 cells and the H1 arms together, from one folder.
LINKS=$(mktemp -d)
trap 'rm -rf "$LINKS"' EXIT
ln -s "$ROOT"/h12/h12-*-s*.json "$ROOT"/h3/h3-*-s*.json "$LINKS"/

H12=$(seq -s ' ' 1 18)
H3=$(seq -s ' ' 1 30)
{
    echo "rerun analyses, plan $PLAN, Slurm job $SLURM_JOB_ID"
    echo "runs repo $(git log --oneline -1)"
    echo "BEAR $BEAR_TAG $(git -C "$BEAR_TREE" log --oneline -1)"
    echo "python $("$PY" --version 2>&1), kernel $(uname -r)"
    echo "logs $ROOT (h12 36, h3 120, h2b 24), output $OUT"
    echo "started $(date -Is)"

    step "$PY" scripts/h12_analysis.py --log-dir "$ROOT/h12" --seeds $H12 --arms std-hap std-dip --h1b raw --out "$OUT/h12"
    step "$PY" scripts/h12_explore.py --log-dir "$ROOT/h12" --out "$OUT/h12"
    step "$PY" scripts/a2_danger_share.py --log-dir "$ROOT/h12" --seeds $H12 --arms std-hap --out "$OUT/h12"
    step "$PY" scripts/h3_analysis.py --log-dir "$ROOT/h3" --seeds $H3 --out "$OUT/h3"
    step "$PY" scripts/h3_by_marker.py --log-dir "$ROOT/h3" --seeds $H3 --out "$OUT/h3"
    step env PYTHONPATH="$BEAR_TREE" "$PY" scripts/h5_analysis.py --log-dir "$ROOT/h3" --seeds $H3 --h3-only --out "$OUT/h5"
    step "$PY" scripts/mutation_direction.py --log-dir "$ROOT/h3" --out "$OUT/mutation_direction"
    step "$PY" scripts/known_answer.py --log-dir "$LINKS" --h3-seeds $H3 --h12-seeds $H12 \
        --h12-arms std-hap std-dip --out "$OUT/known_answer"
    step "$PY" scripts/h2b_analysis.py --rerun --first "$ROOT/h12" --logs "$ROOT/h2b" --seeds 31-42 --out "$OUT/h2b"
    step "$PY" scripts/h4_crosses_062.py --out "$OUT/h4"
    step "$PY" scripts/cluster_intervals.py --self-test
    step "$PY" scripts/cluster_intervals.py --results "$OUT" --without-name-effect --out "$OUT/cluster_intervals"
    step "$PY" scripts/rerun_tests.py --results "$OUT" --out "$OUT/tests"
    step "$PY" scripts/run_table.py --set rerun-h12 --log-dir "$ROOT/h12" --out "$OUT/runs/h12"
    step "$PY" scripts/run_table.py --set rerun-h3 --log-dir "$ROOT/h3" --out "$OUT/runs/h3"
    step "$PY" scripts/run_table.py --set b --log-dir "$ROOT/h2b" --out "$OUT/runs/b"

    # run_facts.py checks each log against its manifest line by sha256, from a list.
    mkdir -p "$OUT/run-facts"
    LIST=$OUT/run-facts/rerun-logs.tsv
    printf 'set\tfolder_on_dgx1\tfile\tbytes\tsha256\n' > "$LIST"
    listed() {   # set, folder under $ROOT, then the logs
        local set=$1 folder=$2; shift 2
        for f in "$@"; do
            printf '%s\t%s\t%s\t%s\t%s\n' "$set" "behavioral-genetics-logs-rerun/$folder" "$(basename "$f")" \
                "$(stat -c %s "$f")" "$(sha256sum "$f" | cut -d' ' -f1)" >> "$LIST"
        done
    }
    listed h1-h1b h12 "$ROOT"/h12/h12-*-s*.json
    listed h3 h3 "$ROOT"/h3/h3-*-s*.json
    listed configuration-B h2b "$ROOT"/h2b/h12-*-s*.json
    step "$PY" scripts/run_facts.py "$RUNS" "$WORK" "$OUT/run-facts/run_facts.json" --list "$LIST" \
        --manifest "$RUNS/runs/manifest-rerun.jsonl" --sets h1-h1b=36 h3=120 configuration-B=24
    echo "all rerun analyses finished $(date -Is)"
} 2>&1 | tee "$OUT/rerun_analyses.txt"
exit "${PIPESTATUS[0]}"
