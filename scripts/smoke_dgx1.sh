#!/usr/bin/env bash
# Smoke run for amendment 1: three H3 sims (interpret, predator) at once on
# dgx1, for TICKS ticks (default 18,000, 30 min), to size the final campaigns.
# It uses the same settings as scripts/h3_production.sh except the tick count.
# Not a final run. Its logs go to their own LOG_DIR. See DGX1_SETUP.md.
set -euo pipefail

URL=${BASE_URL:?set BASE_URL}
TICKS=${TICKS:-18000}
mkdir -p "${LOG_DIR:?set LOG_DIR}"

BASE=(--ticks "$TICKS" --creatures 30 --template-defaults off --founder-draw locus
      --spontaneous-fraction 0 --physiology fixed --speech off --shadow on
      --mutation-rate 0.05 --top-p 0.95 --top-k 20 --lock-epoch predator_bloom
      --model "${MODEL:?set MODEL}" --base-url "$URL"
      --sim-param metabolism=0.10 --sim-param food_energy=12 --sim-param food_spawn_rate=0.05
      --sim-param starvation_damage=2 --sim-param weather_damage=1.2 --sim-param predator_damage=35
      --sim-param predator_speed=2.5 --sim-param predator_cooldown=3
      --sim-param predator_driveoff_grace=20 --sim-param predator_driveoff_count=5
      --sim-param predator_interval=75)

[ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' "$URL/models")" = 200 ] \
    || { echo "the model server does not answer at $URL" >&2; exit 1; }

pids=()
for seed in 1 2 3; do
    echo "smoke-dgx1-s$seed started $(date -Is)"
    BEAR_MARKER_MODE=interpret BEAR_MARKER_INTERPRETER=llm \
        scripts/run_sim.sh "smoke-dgx1-s$seed" -- "${BASE[@]}" --seed "$seed" \
        > "$LOG_DIR/smoke-dgx1-s$seed.stdout" 2>&1 &
    pids+=($!)
    sleep 60
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "smoke finished $(date -Is), status $status"
exit "$status"
