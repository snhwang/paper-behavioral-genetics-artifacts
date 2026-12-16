#!/usr/bin/env bash
# H1 and H2 production runs (paper repo design/experiments.md, H1 and H2,
# decided 2026-10-13).
#
# Three arms: standard expression haploid (H1 and H2), fixed expression haploid
# (H2), standard expression diploid_dominant (H1b). Epochs cycle. Runs go two
# seeds at a time, six runs per batch, two of every arm.
#
# Guards, as in h3_production.sh: the runs of a batch start STAGGER seconds
# apart (default 60); before each batch the driver waits until the model server
# answers; a run with any failed breeding, or with no log, is set aside in
# aborted/ and run again, up to three attempts in all.
#
# Usage: BEAR_FOUNDER_ALLELES=... scripts/h12_production.sh
# BATCHES overrides the seed groups (default "1 2 3 4 5 6", one seed of every
# arm per batch, three runs at a time), MODEL and BASE_URL the server. Six runs at
# once took the GPU past 84 GB on 2026-10-13 (about 2 GB a run), so do not group
# seeds.
set -u
cd "$(dirname "$0")/.." || exit 1
: "${BEAR_FOUNDER_ALLELES:?set BEAR_FOUNDER_ALLELES to founders/founders_reviewed.json}"
LOG_DIR=${LOG_DIR:-$HOME/Work/behavioral-genetics-logs}
STAGGER=${STAGGER:-60}
URL=${BASE_URL:-http://localhost:8355/v1}

BASE=(--ticks 30000 --creatures 30 --template-defaults off --founder-draw locus
      --spontaneous-fraction 0 --physiology fixed --speech off --shadow on
      --mutation-rate 0.05 --top-p 0.95 --top-k 20
      --model "${MODEL:-Qwen3.8-27B}" --base-url "$URL"
      --sim-param metabolism=0.10 --sim-param food_energy=12 --sim-param food_spawn_rate=0.05
      --sim-param starvation_damage=2 --sim-param weather_damage=1.2 --sim-param predator_damage=35
      --sim-param predator_speed=2.5 --sim-param predator_cooldown=3
      --sim-param predator_interval=75 --sim-param predator_driveoff_grace=20
      --sim-param predator_driveoff_count=5)
# EXTRA_ARGS adds run.py options to every run, after the ones above, so a later
# option wins. Empty for the paper's campaigns. The rerun passes BEAR 0.6.2's
# settings explicitly, so that each run's arguments record them.
read -r -a EXTRA <<< "${EXTRA_ARGS:-}"
BASE+=("${EXTRA[@]}")
# ONLY_ARMS limits a campaign to some arms, such as "std-dip": the diploid arm
# was rerun alone once diploid founders carried two alleles (bear-dev 73bb685).
read -r -a ARMS <<< "${ONLY_ARMS:-std-hap fixed-hap std-dip}"

# launch <arm> <seed>, in the background.
launch() {
    local arm=$1 seed=$2 name="h12-$1-s$2"
    case "$arm" in
        std-hap)
            BEAR_MARKER_MODE=conserve \
                scripts/run_sim.sh "$name" -- "${BASE[@]}" --ploidy haploid --seed "$seed" \
                > /dev/null 2>&1 & ;;
        fixed-hap)
            BEAR_MARKER_MODE=conserve BEAR_EXPRESSION=fixed \
                scripts/run_sim.sh "$name" -- "${BASE[@]}" --ploidy haploid --seed "$seed" \
                > /dev/null 2>&1 & ;;
        std-dip)
            BEAR_MARKER_MODE=conserve \
                scripts/run_sim.sh "$name" -- "${BASE[@]}" --ploidy diploid_dominant --seed "$seed" \
                > /dev/null 2>&1 & ;;
    esac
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
# A run that stopped early still leaves an autosaved log, so a sound run must
# also have logged reaching its tick limit.
problem() {
    local name=$1 n
    [ -s "$LOG_DIR/$name.json" ] || { echo "no log"; return; }
    grep -q "Tick limit .* reached" "$LOG_DIR/$name.stdout" 2>/dev/null || { echo "did not finish"; return; }
    n=$(grep -c "Breeding failed" "$LOG_DIR/$name.stdout" 2>/dev/null)
    [ "${n:-0}" -eq 0 ] || echo "$n failed breedings"
}

# To stop the campaign, create $LOG_DIR/h12.stop. The driver finishes the batch
# it is running and starts no other. Killing the driver instead kills its runs.
STOP_FILE="$LOG_DIR/h12.stop"

for group in ${BATCHES:-1 2 3 4 5 6}; do
    if [ -e "$STOP_FILE" ]; then
        echo "stop file found, no further batches $(date -Is)"
        break
    fi
    cells=()
    for s in ${group//,/ }; do
        for arm in "${ARMS[@]}"; do cells+=("$arm:$s"); done
    done
    for attempt in 1 2 3; do
        wait_for_server || exit 1
        echo "seeds $group attempt $attempt started $(date -Is): ${cells[*]}"
        first=1
        for cell in "${cells[@]}"; do
            [ "$first" -eq 1 ] || sleep "$STAGGER"
            first=0
            launch "${cell%%:*}" "${cell##*:}"
        done
        wait
        retry=()
        for cell in "${cells[@]}"; do
            name="h12-${cell%%:*}-s${cell##*:}"
            why=$(problem "$name")
            [ -z "$why" ] && continue
            echo "  $name: $why, set aside"
            mkdir -p "$LOG_DIR/aborted"
            for ext in json stdout; do
                [ -e "$LOG_DIR/$name.$ext" ] && mv "$LOG_DIR/$name.$ext" "$LOG_DIR/aborted/$name-attempt$attempt.$ext"
            done
            retry+=("$cell")
        done
        [ ${#retry[@]} -eq 0 ] && break
        cells=("${retry[@]}")
    done
    [ ${#retry[@]} -eq 0 ] || echo "seeds $group: ${retry[*]} still unsound after three attempts"
    echo "seeds $group finished $(date -Is)"
done
echo "H1 and H2 production runs ended $(date -Is)"
