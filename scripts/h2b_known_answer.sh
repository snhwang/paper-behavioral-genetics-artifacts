#!/usr/bin/env bash
# Amendment 6: h2b_analysis.py's known-answer mode on copies of the first set's
# 12 H2 logs (WSL, the stage 1 venv). Usage: bash scripts/h2b_known_answer.sh LOGS OUT
set -euo pipefail
cd "$(dirname "$0")/.."
"$HOME/venvs/bear-sessions/bin/python" -I scripts/h2b_analysis.py --known-answer --logs "${1:?}" --out "${2:?}"
