#!/usr/bin/env bash
# Amendment 6: run founders_b_check.py at the exported tag in WSL (CPU, offline).
# Usage: bash scripts/founders_b_check.sh TREE OUT.json
set -euo pipefail
cd "$(dirname "$0")/.."
TREE=${1:?the exported tag alife-final-runs}
HF_HUB_OFFLINE=1 "$HOME/venvs/bear-sessions/bin/python" -I scripts/founders_b_check.py "$TREE" \
    founders/founders_reviewed.json founders/founders_B.json founders/physiology_first_set.json "${2:?}"
