#!/usr/bin/env bash
# serve.sh — minimal reference launcher for the two OpenAI-compatible model
# servers the pipeline needs: an EMBEDDING model and an INSTRUCT model.
#
# This is a GENERIC starting point you adapt to your hardware. The original
# experiments used a cluster-specific launcher that is not redistributed. Any
# OpenAI-compatible server works (vLLM, TGI, SGLang, or a hosted API). If you
# use a hosted API instead of serving locally, you can skip this script
# entirely and point the pipeline at your endpoints (see the README's
# "Endpoints" notes and discover_servers.py / the --base-url flags).
#
# Endpoints are exposed on localhost so discover_servers.py finds them
# (it probes localhost:8000-8020 for /v1/models and classifies embed vs
# instruct by model name).
#
# Usage:
#   ./serve.sh up        # launch embed (:8003) + instruct (:8004) via vLLM
#   ./serve.sh status    # show which endpoints are reachable
#   ./serve.sh down      # stop servers launched by this script
#
# Requires: pip install vllm, and a CUDA GPU with enough memory per model.
# Override models/ports/dtype via environment variables (see below).
set -euo pipefail

EMBED_MODEL="${EMBED_MODEL:-Qwen/Qwen3-Embedding-8B}"
INSTRUCT_MODEL="${INSTRUCT_MODEL:-Qwen/Qwen3-32B}"
EMBED_PORT="${EMBED_PORT:-8003}"
INSTRUCT_PORT="${INSTRUCT_PORT:-8004}"
DTYPE="${DTYPE:-auto}"
LOG_DIR="${LOG_DIR:-logs}"
PID_DIR="${PID_DIR:-.serve_pids}"

mkdir -p "$LOG_DIR" "$PID_DIR"

start() {
    local name="$1" model="$2" port="$3"; shift 3
    if curl -sf "http://localhost:${port}/v1/models" >/dev/null 2>&1; then
        echo "[$name] already serving on :${port}"
        return
    fi
    echo "[$name] launching ${model} on :${port} ..."
    nohup vllm serve "$model" --port "$port" --dtype "$DTYPE" "$@" \
        > "${LOG_DIR}/${name}_${port}.log" 2>&1 &
    echo $! > "${PID_DIR}/${name}.pid"
    echo "[$name] pid $(cat "${PID_DIR}/${name}.pid") — logs: ${LOG_DIR}/${name}_${port}.log"
}

case "${1:-}" in
    up)
        # The embedding model is served with vLLM's embed task; the instruct
        # model with the default (generate) task.
        start embed    "$EMBED_MODEL"    "$EMBED_PORT"    --task embed
        start instruct "$INSTRUCT_MODEL" "$INSTRUCT_PORT"
        echo "Launched. Models take a minute to load; check with: ./serve.sh status"
        ;;
    status)
        for pair in "embed:${EMBED_PORT}" "instruct:${INSTRUCT_PORT}"; do
            name="${pair%%:*}"; port="${pair##*:}"
            if curl -sf "http://localhost:${port}/v1/models" >/dev/null 2>&1; then
                echo "[$name] UP   :${port}"
            else
                echo "[$name] down :${port}"
            fi
        done
        ;;
    down)
        shopt -s nullglob
        for f in "${PID_DIR}"/*.pid; do
            pid="$(cat "$f")"
            echo "stopping $(basename "$f" .pid) (pid ${pid})"
            kill "$pid" 2>/dev/null || true
            rm -f "$f"
        done
        ;;
    *)
        echo "Usage: $0 {up|status|down}"
        exit 1
        ;;
esac
