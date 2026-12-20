#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
PID_FILE="$DIR/server.pid"

if [ ! -f "$PID_FILE" ]; then
    echo "No server.pid found."
    exit 0
fi

PID="$(cat "$PID_FILE")"
if kill -0 "$PID" 2>/dev/null; then
    CMDLINE="$(tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null || true)"
    if echo "$CMDLINE" | grep -qE 'supervise\.sh|museglimmer-hip'; then
        echo "Stopping museglimmer-hip (PID $PID)..."
        kill -TERM "$PID" || true
        for i in $(seq 1 24); do
            if ! kill -0 "$PID" 2>/dev/null; then break; fi
            sleep 0.5
        done
        if kill -0 "$PID" 2>/dev/null; then
            kill -KILL "$PID" || true
        fi
    else
        echo "Stale PID $PID belongs to another process ($CMDLINE); not killing."
    fi
fi
rm -f "$PID_FILE"
echo "Stopped."
