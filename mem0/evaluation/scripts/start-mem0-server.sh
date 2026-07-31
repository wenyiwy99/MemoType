#!/usr/bin/env bash
# Start the Mem0 OSS server without Docker.
#
# Runs the same application as the `mem0` service in ../docker-compose.yml
# (docker/mem0/main.py) against the standalone Qdrant started by
# ./start-qdrant.sh. Use this when a Docker daemon is unavailable; the Docker
# path is otherwise equivalent and preferred.
#
# Prerequisites:
#   python -m pip install -r ../requirements.txt
#   python -m pip install -r ../docker/mem0/requirements.txt
#   python -m pip install -e ../..            # the mem0 library in this repo
#   ./start-qdrant.sh                          # in another shell
#
# Usage:
#   ./start-mem0-server.sh           # reuse the existing memory store
#   ./start-mem0-server.sh --fresh   # drop the store and re-ingest from scratch
#
# Note: when running a long evaluation, detach the server from the shell
# session (`setsid nohup ./start-mem0-server.sh &`). Otherwise the server dies
# with the session while the benchmark keeps going and only reports connection
# errors.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_DIR="$(dirname "$SCRIPT_DIR")"
REPO_ROOT="$(dirname "$EVAL_DIR")"
RUNTIME_DIR="$EVAL_DIR/.runtime"

PYTHON="${PYTHON:-python3}"
COLLECTION="${COLLECTION_NAME:-memories_contriever}"
QDRANT_HOST="${QDRANT_HOST:-127.0.0.1}"
QDRANT_PORT="${QDRANT_HTTP_PORT:-6333}"
HOST="${MEM0_SERVER_HOST:-127.0.0.1}"
PORT="${MEM0_SERVER_PORT:-8888}"

CONFIG="$RUNTIME_DIR/mem0-local-config.yaml"
HISTORY_DIR="$RUNTIME_DIR/mem0_history"

if [[ "${1:-}" == "--fresh" ]]; then
    echo "Dropping Qdrant collections and the history database."
    for c in "$COLLECTION" "${COLLECTION}_entities"; do
        curl -s -X DELETE "http://${QDRANT_HOST}:${QDRANT_PORT}/collections/$c" > /dev/null || true
    done
    rm -rf "$HISTORY_DIR"
fi
mkdir -p "$HISTORY_DIR"

# Mirrors ../mem0-config.yaml, with the Qdrant container swapped for the
# standalone server. Written at startup so no absolute path is committed.
cat > "$CONFIG" <<EOF
version: "v1.1"
llm:
  provider: openai
  config:
    model: gpt-4o-mini
    temperature: 0.1
embedder:
  provider: huggingface
  config:
    model: facebook/contriever
    embedding_dims: 768
vector_store:
  provider: qdrant
  config:
    host: $QDRANT_HOST
    port: $QDRANT_PORT
    collection_name: $COLLECTION
    embedding_model_dims: 768
history_db_path: $HISTORY_DIR/history.db
EOF

# OPENAI_API_KEY / OPENAI_BASE_URL for fact extraction. Same file the benchmark
# and docker-compose read, so extraction, answering and judging share a provider.
if [[ -f "$EVAL_DIR/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$EVAL_DIR/.env"
    set +a
else
    echo "Warning: $EVAL_DIR/.env not found; copy .env.example and fill it in." >&2
fi

export MEM0_CONFIG_PATH="$CONFIG"
# Keep the model cache inside the repo unless the caller overrides it.
export HF_HOME="${HF_HOME:-$RUNTIME_DIR/huggingface}"

cd "$REPO_ROOT/evaluation/docker/mem0"
echo "Starting Mem0 server on ${HOST}:${PORT}."
echo "Ready when it logs 'Application startup complete' (~20s, loads Contriever)."
exec "$PYTHON" -m uvicorn main:app --host "$HOST" --port "$PORT"
