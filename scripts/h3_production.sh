#!/usr/bin/env bash
# H3 production runs (paper repo design/experiments.md, H3, decided 2026-10-12).
#
# Four cells: conserve or interpret, with the predator or without. Both arms are
# locked to predator_bloom, so only the predator differs. Six batches, one seed
# of every cell per batch, four runs at once.
#
# Guards, added after the model server crashed during the first campaign:
# - runs start STAGGER seconds apart (default 60), so their founders'
#   requests do not all arrive at once;
# - before each start the driver waits until the model server answers;
# - a run with a failed breeding, no log, or no tick-limit line is set aside
#   in aborted/ and run again, up to three attempts in all.
# RUN_SIM replaces scripts/run_sim.sh, for testing the driver without runs.
#
# Usage: BEAR_FOUNDER_ALLELES=... scripts/h3_production.sh
# SEEDS overrides the seeds, MODEL and BASE_URL the model server.
set -u
cd "$(dirname "$0")/.." || exit 1
: "${BEAR_FOUNDER_ALLELES:?set BEAR_FOUNDER_ALLELES to founders/founders_reviewed.json}"
# A test (RUN_SIM set) must never touch real logs. It needs LOG_DIR set
# explicitly, to a directory with no real log in it. On 2026-10-18 a test whose
# LOG_DIR came out empty fell back to the default and overwrote eight real logs.
if [ -n "${RUN_SIM:-}" ]; then
    if [ -z "${LOG_DIR:-}" ]; then
        echo "RUN_SIM is set, so LOG_DIR must be set too, to a test directory" >&2
        exit 2
    fi
    if find "$LOG_DIR" -maxdepth 2 -name '*.json' -size +1M -print -quit 2>/dev/null | grep -q .; then
        echo "$LOG_DIR holds real logs, and a test must not run there" >&2
        exit 2
    fi
fi
LOG_DIR=${LOG_DIR:-$HOME/Work/behavioral-genetics-logs}
STAGGER=${STAGGER:-60}
RUN_SIM=${RUN_SIM:-scripts/run_sim.sh}
URL=${BASE_URL:-http://localhost:8355/v1}

BASE=(--ticks 30000 --creatures 30 --template-defaults off --founder-draw locus
      --spontaneous-fraction 0 --physiology fixed --speech off --shadow on
      --mutation-rate 0.05 --top-p 0.95 --top-k 20 --lock-epoch predator_bloom
      --model "${MODEL:-Qwen3.8-27B}" --base-url "$URL"
      --sim-param metabolism=0.10 --sim-param food_energy=12 --sim-param food_spawn_rate=0.05
      --sim-param starvation_damage=2 --sim-param weather_damage=1.2 --sim-param predator_damage=35
      --sim-param predator_speed=2.5 --sim-param predator_cooldown=3
      --sim-param predator_driveoff_grace=20 --sim-param predator_driveoff_count=5)
# With the predator, it returns after 0.4 x 75 = 30 s in predator_bloom. Without, never.
# EXTRA_ARGS adds run.py options to every run, after the ones above, so a later
# option wins. Empty for the paper's campaigns. The rerun passes BEAR 0.6.2's
# settings explicitly, so that each run's arguments record them.
read -r -a EXTRA <<< "${EXTRA_ARGS:-}"
BASE+=("${EXTRA[@]}")
PRED=(--sim-param predator_interval=75)
NOPRED=(--sim-param predator_interval=1e9)

# launch <mode> <arm> <seed>, in the background.
launch() {
    local mode=$1 arm=$2 seed=$3 arm_args
    if [ "$arm" = pred ]; then arm_args=("${PRED[@]}"); else arm_args=("${NOPRED[@]}"); fi
    if [ "$mode" = interpret ]; then
        BEAR_MARKER_MODE=interpret BEAR_MARKER_INTERPRETER=llm \
            "$RUN_SIM" "h3-$mode-$arm-s$seed" -- "${BASE[@]}" "${arm_args[@]}" --seed "$seed" \
            > /dev/null 2>&1 &
    else
        BEAR_MARKER_MODE=conserve \
            "$RUN_SIM" "h3-$mode-$arm-s$seed" -- "${BASE[@]}" "${arm_args[@]}" --seed "$seed" \
            > /dev/null 2>&1 &
    fi
}

# wait_for_server: until the model server answers, up to 20 minutes.
wait_for_server() {
    local i
    for i in $(seq 1 120); do
        [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' "$URL/models")" = 200 ] && return 0
        sleep 10
    done
    echo "the model server has not answered for 20 minutes, stopping $(date -Is)"
    return 1
}

# problem <run name>: why the run must be repeated, or nothing if it is sound.
problem() {
    local name=$1 n
    [ -s "$LOG_DIR/$name.json" ] || { echo "no log"; return; }
    # A run that stopped early still leaves an autosaved log (fixed 2026-10-13).
    grep -q "Tick limit .* reached" "$LOG_DIR/$name.stdout" 2>/dev/null || { echo "did not finish"; return; }
    n=$(grep -c "Breeding failed" "$LOG_DIR/$name.stdout" 2>/dev/null)
    [ "${n:-0}" -eq 0 ] || echo "$n failed breedings"
}

# The runs go through a pool of MAX_PARALLEL at a time (default 3: four at once
# beside the SGLang server risks the GPU's 85 GB line). The queue is seed by
# seed, the four cells of a seed in a row, so the cells share time and load.
# When a run ends, the next starts. A run that is unsound goes to the back of
# the queue for another attempt, up to three in all.
#
# To stop, create $LOG_DIR/h3.stop: no further run starts, and the driver waits
# for the running ones. Killing the driver kills its runs.
MAX_PARALLEL=${MAX_PARALLEL:-3}
STOP_FILE="$LOG_DIR/h3.stop"

queue=()
for s in ${SEEDS:-1 2 3 4 5 6}; do
    for cell in conserve:pred conserve:nopred interpret:pred interpret:nopred; do
        queue+=("$cell:$s:1")
    done
done
declare -A running=()         # pid -> mode:arm:seed:attempt
starting=1

start_next() {
    local job=${queue[0]} mode arm seed attempt
    queue=("${queue[@]:1}")
    IFS=: read -r mode arm seed attempt <<< "$job"
    echo "h3-$mode-$arm-s$seed attempt $attempt started $(date -Is)"
    launch "$mode" "$arm" "$seed"
    running[$!]=$job
}

finish() {
    local pid=$1 job=${running[$1]} mode arm seed attempt name why ext
    unset "running[$pid]"
    IFS=: read -r mode arm seed attempt <<< "$job"
    name="h3-$mode-$arm-s$seed"
    why=$(problem "$name")
    if [ -z "$why" ]; then
        echo "$name finished $(date -Is)"
        return
    fi
    echo "  $name: $why, set aside"
    mkdir -p "$LOG_DIR/aborted"
    for ext in json stdout; do
        [ -e "$LOG_DIR/$name.$ext" ] && mv "$LOG_DIR/$name.$ext" "$LOG_DIR/aborted/$name-attempt$attempt.$ext"
    done
    if [ "$attempt" -lt 3 ]; then
        queue+=("$mode:$arm:$seed:$((attempt + 1))")
    else
        echo "  $name still unsound after three attempts"
    fi
}

while [ ${#queue[@]} -gt 0 ] || [ ${#running[@]} -gt 0 ]; do
    while [ "$starting" -eq 1 ] && [ ${#running[@]} -lt "$MAX_PARALLEL" ] && [ ${#queue[@]} -gt 0 ]; do
        if [ -e "$STOP_FILE" ]; then
            echo "stop file found, no further runs start $(date -Is)"
            starting=0
            break
        fi
        if ! wait_for_server; then
            starting=0
            break
        fi
        start_next
        [ ${#running[@]} -lt "$MAX_PARALLEL" ] && [ ${#queue[@]} -gt 0 ] && sleep "$STAGGER"
    done
    [ ${#running[@]} -eq 0 ] && break
    wait -n -p done_pid
    finish "$done_pid"
done
[ ${#queue[@]} -eq 0 ] || echo "not started: ${queue[*]}"
echo "H3 production runs ended $(date -Is)"
