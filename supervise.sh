#!/usr/bin/env bash
set -uo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: supervise.sh <log_file> <binary> [args...]" >&2
    exit 1
fi

LOG_FILE="$1"
shift

child=""
stopping=0

shutdown_child() {
    stopping=1
    if [ -n "$child" ] && kill -0 "$child" 2>/dev/null; then
        kill -TERM "$child" 2>/dev/null || true
        for _ in $(seq 1 20); do
            if ! kill -0 "$child" 2>/dev/null; then break; fi
            sleep 0.5
        done
        if kill -0 "$child" 2>/dev/null; then
            kill -KILL "$child" 2>/dev/null || true
        fi
        wait "$child" 2>/dev/null || true
    fi
    exit 0
}

trap shutdown_child TERM INT

rapid_exits=0

while true; do
    start_ts=$(date +%s)
    "$@" >>"$LOG_FILE" 2>&1 &
    child=$!

    rc=0
    wait "$child" || rc=$?
    child=""

    if [ "$stopping" -eq 1 ]; then
        exit 0
    fi

    now_ts=$(date +%s)
    elapsed=$((now_ts - start_ts))
    stamp="$(date '+%Y-%m-%d %H:%M:%S')"
    echo "[supervisor] exit code $rc at $stamp (uptime ${elapsed}s)" >>"$LOG_FILE"

    if [ "$rc" -ne 0 ]; then
        crash_tag="$(date '+%Y%m%d-%H%M%S')"
        crash_file="${LOG_FILE}.crash-${crash_tag}"
        cp -p "$LOG_FILE" "$crash_file" 2>/dev/null || cp "$LOG_FILE" "$crash_file" 2>/dev/null || true
        chmod 600 "$crash_file" 2>/dev/null || true
        # Keep only the last 5 crash logs
        ls -1t "${LOG_FILE}".crash-* 2>/dev/null | tail -n +6 | xargs -r rm -f
        # Rotate server.log so crash archives do not grow cumulatively
        : > "$LOG_FILE"
        chmod 600 "$LOG_FILE" 2>/dev/null || true
        echo "[supervisor] previous crash saved to $(basename "$crash_file"); restarting in 2s (exit code $rc at $stamp)" >>"$LOG_FILE"
    fi

    if [ "$elapsed" -lt 30 ]; then
        rapid_exits=$((rapid_exits + 1))
    else
        rapid_exits=0
    fi

    if [ "$rapid_exits" -ge 3 ]; then
        echo "[supervisor] giving up after $rapid_exits exits within 30s of starting" >>"$LOG_FILE"
        exit "$rc"
    fi

    if [ "$rc" -eq 0 ]; then
        exit 0
    fi

    sleep 2
done
