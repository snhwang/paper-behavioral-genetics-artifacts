#!/usr/bin/env bash
# Run one evolutionary-ecosystem simulation and record it in runs/manifest.jsonl.
#
# Usage: scripts/run_sim.sh <name> -- <run.py arguments>
# See README.md for the environment variables.
set -euo pipefail

if [ $# -lt 2 ] || [ "$2" != "--" ]; then
    echo "usage: $0 <name> -- <run.py arguments>" >&2
    exit 2
fi
name=$1
shift 2
no_llm=0; top_p=0; top_k=0
for arg in "$@"; do
    case "$arg" in
        --output|--output=*|--port|--port=*)
            echo "$0: do not pass $arg, the wrapper sets it" >&2
            exit 2 ;;
        --no-llm) no_llm=1 ;;
        --top-p|--top-p=*) top_p=1 ;;
        --top-k|--top-k=*) top_k=1 ;;
    esac
done
# A run with the model must say how its rewrites sample. Omitted, the server
# decides, and since 2026-10-12 the workstation's vLLM supplies no truncation
# at all (--generation-config=vllm) where it used to supply 0.95 and 20.
if [ "$no_llm" -eq 0 ] && { [ "$top_p" -eq 0 ] || [ "$top_k" -eq 0 ]; } \
        && [ "${ALLOW_SERVER_SAMPLING:-0}" != "1" ]; then
    echo "$0: a run with the model needs --top-p and --top-k (the paper's runs use" \
         "0.95 and 20). Set ALLOW_SERVER_SAMPLING=1 to leave them to the server." >&2
    exit 2
fi

here=$(cd "$(dirname "$0")/.." && pwd)
BEAR_TREE=${BEAR_TREE:-$HOME/Work/bear-dev}
PY=${PY:-$HOME/Work/paper-behavioral-genetics-artifacts/.venv/bin/python}
LOG_DIR=${LOG_DIR:-$HOME/Work/behavioral-genetics-logs}
MANIFEST=${MANIFEST:-$here/runs/manifest.jsonl}
# The rerun (paper repo design/rerun-plan-2026-12-12.md and its amendment 1)
# keeps its logs and its manifest apart from the paper's runs. A log folder
# under behavioral-genetics-logs-rerun goes with a manifest-rerun*.jsonl and
# nothing else, and the other way round.
case "$LOG_DIR" in
    */behavioral-genetics-logs-rerun|*/behavioral-genetics-logs-rerun/*) in_rerun=1 ;;
    *) in_rerun=0 ;;
esac
case "$MANIFEST" in
    */manifest-rerun*.jsonl) manifest_rerun=1 ;;
    *) manifest_rerun=0 ;;
esac
if [ "$in_rerun" -ne "$manifest_rerun" ]; then
    echo "$0: the log folder $LOG_DIR and the manifest $MANIFEST must both be the" \
         "rerun's or both not" >&2
    exit 2
fi
mkdir -p "$LOG_DIR"

out="$LOG_DIR/$name.json"
if [ -e "$out" ] || compgen -G "$LOG_DIR/${name}_[0-9][0-9].json" > /dev/null; then
    echo "$0: logs named $name already exist in $LOG_DIR" >&2
    exit 2
fi

commit=$(git -C "$BEAR_TREE" rev-parse HEAD)
dirty=$(git -C "$BEAR_TREE" status --porcelain --untracked-files=no | wc -l)
if [ "$dirty" -ne 0 ] && [ "${ALLOW_DIRTY:-0}" != "1" ]; then
    echo "$0: $BEAR_TREE has uncommitted changes. Commit them, or set ALLOW_DIRTY=1." >&2
    exit 2
fi
port=$("$PY" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
started=$(date -Is)

# The local model server's container, read before and after the run: its name,
# when it was created and how often Docker has restarted it. A change means the
# server went down or was replaced during the run, whether or not a breeding
# failed. The container is the one publishing MODEL_PORT (default 8355), so a
# switch of server (vLLM to SGLang, 2026-10-13) needs no edit here.
# MODEL_CONTAINER names it instead. Where none is found the record says so.
# MODEL_HOST, an ssh alias, reads a server on another machine (dgx2 for the
# final runs). A container with host networking publishes no port, so there
# MODEL_CONTAINER is needed too.
MODEL_PORT=${MODEL_PORT:-8355}
MODEL_HOST=${MODEL_HOST:-}
server_docker() {
    if [ -n "$MODEL_HOST" ]; then
        ssh -o BatchMode=yes -o ConnectTimeout=10 "$MODEL_HOST" "docker $(printf '%q ' "$@")"
    else
        docker "$@"
    fi
}
server_state() {
    local c=${MODEL_CONTAINER:-} where=${MODEL_HOST:+ on $MODEL_HOST}
    [ -n "$c" ] || c=$(server_docker ps --filter "publish=$MODEL_PORT" --format '{{.Names}}' 2>/dev/null | head -1)
    if [ -z "$c" ]; then
        echo "no container publishes port $MODEL_PORT$where"
        return
    fi
    local state
    if state=$(server_docker inspect -f '{{.Name}} {{.Created}} restarts={{.RestartCount}}' "$c" 2>/dev/null); then
        echo "$state$where"
    else
        echo "$c: not found$where"
    fi
}
server_before=$(server_state)

set +e
(
    cd "$BEAR_TREE"
    PYTHONPATH="$BEAR_TREE" HF_HUB_OFFLINE=1 \
        "$PY" examples/evolutionary_ecosystem/run.py --output "$out" --port "$port" "$@"
) 2>&1 | tee "$LOG_DIR/$name.stdout"
status=${PIPESTATUS[0]}
set -e
server_after=$(server_state)

"$PY" "$here/scripts/manifest.py" --name "$name" --log-dir "$LOG_DIR" --commit "$commit" \
    --dirty "$dirty" --started "$started" --status "$status" --manifest "$MANIFEST" \
    --server-before "$server_before" --server-after "$server_after" \
    -- "$@"
exit "$status"
