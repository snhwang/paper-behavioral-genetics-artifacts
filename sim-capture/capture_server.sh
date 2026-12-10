#!/usr/bin/env bash
# Live viewer for Figure 2 and the recording in the Zenodo record (README.md, Figures).
# The code of the BEAR tag alife-final-runs, the arguments of h3-conserve-pred-s1
# without --ticks (so the app serves its viewer), and speech off.
# The run used for the figure set TREE to a `git archive` of the tag, FOUNDERS to
# founders/founders_reviewed.json, and MODEL to a local Ollama model
# (mistral-nemo-131k:latest), since the runs' model server was retired. The paths
# of that machine are replaced here by these variables.
set -euo pipefail
TREE=${TREE:?set TREE to an unpacked git archive of the BEAR tag alife-final-runs}
FOUNDERS=${FOUNDERS:?set FOUNDERS to founders/founders_reviewed.json}
PY=${PY:-python}
MODEL=${MODEL:-mistral-nemo-131k:latest}
BASE_URL=${BASE_URL:-http://localhost:11434/v1}
export BEAR_FOUNDER_ALLELES=$FOUNDERS
export BEAR_MARKER_MODE=conserve
export BEAR_TREE=$TREE
export PYTHONPATH=$TREE
export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
cd "$TREE"
exec "$PY" examples/evolutionary_ecosystem/run.py \
  --host 127.0.0.1 --port 8003 \
  --creatures 30 --template-defaults off --founder-draw locus \
  --spontaneous-fraction 0 --physiology fixed --speech off --shadow on \
  --mutation-rate 0.05 --top-p 0.95 --top-k 20 --lock-epoch predator_bloom \
  --model "$MODEL" --base-url "$BASE_URL" \
  --sim-param metabolism=0.10 --sim-param food_energy=12 \
  --sim-param food_spawn_rate=0.05 --sim-param starvation_damage=2 \
  --sim-param weather_damage=1.2 --sim-param predator_damage=35 \
  --sim-param predator_speed=2.5 --sim-param predator_cooldown=3 \
  --sim-param predator_driveoff_grace=20 --sim-param predator_driveoff_count=5 \
  --sim-param predator_interval=75 --seed 1
