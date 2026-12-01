#!/usr/bin/env bash
# Run Ollama in Docker, on the CPU, for the live tests (tests/live).
#
#     scripts/live/ollama.sh start   # start it and pull the models (first time: ~2.3 GB)
#     scripts/live/ollama.sh status
#     scripts/live/ollama.sh stop    # remove the container, keep the models
#     scripts/live/ollama.sh purge   # remove the container and the models
#
# Listens on 127.0.0.1:${NOTECAST_LIVE_PORT:-11434}. Models live in the
# Docker volume `notecast-ollama`, so a restart doesn't download them again.
set -euo pipefail

name=notecast-ollama
volume=notecast-ollama
port=${NOTECAST_LIVE_PORT:-11434}
image=${NOTECAST_LIVE_IMAGE:-ollama/ollama:latest}
models=(${NOTECAST_LIVE_MODELS:-llama3.2:3b nomic-embed-text})

wait_ready() {
    for _ in $(seq 1 60); do
        curl -sf "http://127.0.0.1:$port/api/version" >/dev/null && return 0
        sleep 1
    done
    echo "Ollama did not become ready on port $port" >&2
    return 1
}

case "${1:-}" in
start)
    if ! docker container inspect "$name" >/dev/null 2>&1; then
        docker run -d --name "$name" -p "127.0.0.1:$port:11434" \
            -v "$volume:/root/.ollama" "$image" >/dev/null
    else
        docker start "$name" >/dev/null
    fi
    wait_ready
    for model in "${models[@]}"; do
        docker exec "$name" ollama pull "$model" >/dev/null
    done
    echo "Ollama $(curl -sf "http://127.0.0.1:$port/api/version") on http://127.0.0.1:$port with: ${models[*]}"
    echo "run: NOTECAST_LIVE_OLLAMA_URL=http://127.0.0.1:$port uv run pytest tests/live -m live"
    ;;
status)
    docker ps --filter "name=^$name\$" --format '{{.Names}} {{.Status}} {{.Ports}}'
    docker exec "$name" ollama list 2>/dev/null || true
    ;;
stop)
    docker rm -f "$name" >/dev/null 2>&1 || true
    echo "stopped; models kept in volume $volume"
    ;;
purge)
    docker rm -f "$name" >/dev/null 2>&1 || true
    docker volume rm "$volume" >/dev/null 2>&1 || true
    echo "removed container and volume $volume"
    ;;
*)
    echo "usage: $0 start|status|stop|purge" >&2
    exit 2
    ;;
esac
