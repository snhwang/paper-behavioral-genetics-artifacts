#!/usr/bin/env bash
# H2 stage 3 planning: h2_by_check.py on copies of the first set's 12 H2 logs
# (copied from dgx1's behavioral-genetics-logs-final, read only), in WSL.
set -euo pipefail
cd "$(dirname "$0")"
LOGS=${1:?the folder holding the copied logs}
PY=$HOME/venvs/bear-sessions/bin/python
"$PY" -I h2_by_check.py /mnt/c/Users/Scott/Documents/Work/paper-behavioral-genetics-runs out/h2_by_check_first_set.json \
    "$LOGS"/h12-std-hap-s*.json "$LOGS"/h12-fixed-hap-s*.json
