#!/usr/bin/env bash
# Start a standalone Qdrant server for the LOCOMO benchmark.
#
# This is the no-Docker equivalent of the `qdrant` service in
# ../docker-compose.yml. Use it when a Docker daemon is unavailable.
#
# Do NOT substitute Qdrant's embedded mode (`vector_store.config.path`):
# qdrant_client.local stores vectors and the deleted-vector mask in plain numpy
# arrays with no concurrency control, so parallel ingestion workers hit
# "operands could not be broadcast together" once one worker grows the array
# while another is mid-search. A real server does not have this problem.
#
# Storage lives under evaluation/.runtime/ (gitignored) so nothing is written
# outside this repository.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_DIR="$(dirname "$SCRIPT_DIR")"
RUNTIME_DIR="$EVAL_DIR/.runtime/qdrant"

HTTP_PORT="${QDRANT_HTTP_PORT:-6333}"
GRPC_PORT="${QDRANT_GRPC_PORT:-6334}"

if curl -sf -m 5 "http://127.0.0.1:${HTTP_PORT}/healthz" > /dev/null 2>&1; then
    echo "Qdrant already running on port ${HTTP_PORT}."
    exit 0
fi

# Prefer an explicit override, then a binary on PATH.
BIN="${QDRANT_BIN:-$(command -v qdrant || true)}"
if [[ -z "$BIN" || ! -x "$BIN" ]]; then
    cat >&2 <<'MSG'
Could not find a Qdrant binary.

Either use the Docker path instead (cd evaluation && docker compose up -d),
or install a static Qdrant build and point this script at it:

  QDRANT_BIN=/path/to/qdrant ./scripts/start-qdrant.sh

Release binaries are published on the Qdrant GitHub releases page.
MSG
    exit 1
fi

mkdir -p "$RUNTIME_DIR/storage" "$RUNTIME_DIR/snapshots"

export QDRANT__STORAGE__STORAGE_PATH="$RUNTIME_DIR/storage"
export QDRANT__STORAGE__SNAPSHOTS_PATH="$RUNTIME_DIR/snapshots"
export QDRANT__SERVICE__HTTP_PORT="$HTTP_PORT"
export QDRANT__SERVICE__GRPC_PORT="$GRPC_PORT"
export QDRANT__TELEMETRY_DISABLED=true

echo "Starting Qdrant on port ${HTTP_PORT} (storage: ${RUNTIME_DIR}/storage)"
exec "$BIN"
