#!/usr/bin/env bash
# Restart the Mem0 server if it stops responding, so a long evaluation does not
# spend hours failing every request against a dead server.
#
# Never pass --fresh here: that would wipe already-ingested memories mid-run.
#
# Usage:  ./watchdog-mem0.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_DIR="$(dirname "$SCRIPT_DIR")"
RUNTIME_DIR="$EVAL_DIR/.runtime"
mkdir -p "$RUNTIME_DIR"

LOG="$RUNTIME_DIR/mem0_watchdog.log"
SERVER_LOG="$RUNTIME_DIR/mem0_server.log"
HEALTH="http://${MEM0_SERVER_HOST:-127.0.0.1}:${MEM0_SERVER_PORT:-8888}/health"

while true; do
    if ! curl -sf -m 5 "$HEALTH" > /dev/null 2>&1; then
        echo "[$(date '+%F %T')] server unreachable, restarting" >> "$LOG"
        setsid nohup "$SCRIPT_DIR/start-mem0-server.sh" >> "$SERVER_LOG" 2>&1 < /dev/null &
        sleep 45
        if curl -sf -m 5 "$HEALTH" > /dev/null 2>&1; then
            echo "[$(date '+%F %T')] restart succeeded" >> "$LOG"
        else
            echo "[$(date '+%F %T')] restart failed, see $SERVER_LOG" >> "$LOG"
        fi
    fi
    sleep 30
done
