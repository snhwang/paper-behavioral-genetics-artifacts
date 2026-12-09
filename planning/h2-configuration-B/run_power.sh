#!/usr/bin/env bash
# H2 stage 3 planning: power.py on the approved B draft (WSL, the measurement's venv).
set -euo pipefail
cd "$(dirname "$0")"
POOL=/mnt/c/Users/Scott/Documents/Work/paper-behavioral-genetics-runs/founders/founders_reviewed.json
"$HOME/venvs/bear-sessions/bin/python" -I power.py out/measure_B6.json.gz founders_h2_seeds1-6.json "$POOL" \
    b_draft_v6.json out/h2_by_check_first_set.json out/power_B6.json
