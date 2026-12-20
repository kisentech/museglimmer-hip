#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR="${MODEL_DIR:-./Muse-Glimmer-1.5-30B-INT4}"
PORT="${PORT:-8080}"
HOST="${HOST:-0.0.0.0}"
CTX="${CTX:-1048576}"
KV="${KV:-fq4}"
VISION="${VISION:-1}"
CACHE_RAM_MB="${CACHE_RAM_MB:-16384}"
CACHE_SLOTS="${CACHE_SLOTS:-32}"
DFLASH_DIR="${DFLASH_DIR-./Muse-Glimmer-1.5-30B-INT4-assistant}"
API_KEY_FILE="${API_KEY_FILE:-${DIR}/api.key}"
ALLOW_NO_AUTH="${ALLOW_NO_AUTH:-0}"
PID_FILE="$DIR/server.pid"
LOG_FILE="$DIR/server.log"

if [ -f "$PID_FILE" ]; then
    OLD_PID="$(cat "$PID_FILE")"
    if kill -0 "$OLD_PID" 2>/dev/null && tr '\0' ' ' < "/proc/$OLD_PID/cmdline" 2>/dev/null | grep -qE 'supervise\.sh|museglimmer-hip'; then
        echo "museglimmer-hip already running (PID $OLD_PID). Run ./stop.sh first." >&2
        exit 1
    fi
fi

if pgrep -x llama-server >/dev/null 2>&1; then
    echo "llama-server is currently running. Stop it first so VRAM is free." >&2
    exit 1
fi

if [ ! -d "$MODEL_DIR" ]; then
    echo "Model directory not found: $MODEL_DIR. Set MODEL_DIR=/path/to/Muse-Glimmer-1.5-30B-INT4." >&2
    exit 1
fi

if [ ! -x "$DIR/build/museglimmer-hip" ]; then
    echo "Binary not found: $DIR/build/museglimmer-hip. Build with: cmake -B build && cmake --build build -j 11" >&2
    exit 1
fi

EXTRA_ARGS=()
if [ -f "$API_KEY_FILE" ]; then
    EXTRA_ARGS+=(--api-key-file "$API_KEY_FILE")
else
    case "$HOST" in
        127.0.0.1|::1|localhost) ;;
        *)
            if [ "$ALLOW_NO_AUTH" != "1" ]; then
                echo "Refusing to bind non-loopback HOST=$HOST without API key file ($API_KEY_FILE). Set ALLOW_NO_AUTH=1 to override." >&2
                exit 1
            fi
            ;;
    esac
fi
if [ -n "$DFLASH_DIR" ]; then
    EXTRA_ARGS+=(--dflash "$DFLASH_DIR")
fi
if [ "$VISION" = "1" ]; then
    EXTRA_ARGS+=(--vision)
    if [ -n "${MAX_IMG_TOK:-}" ]; then
        EXTRA_ARGS+=(--max-image-tokens "$MAX_IMG_TOK")
    fi
fi

: > "$LOG_FILE"
chmod 600 "$LOG_FILE"

# Run supervisor + server inside MemorySwapMax=0 scope to keep pinned coherent buffers out of zram.
setsid systemd-run --user --scope -p MemorySwapMax=0 \
    "$DIR/supervise.sh" "$LOG_FILE" \
    "$DIR/build/museglimmer-hip" --serve "$MODEL_DIR" \
    --host "$HOST" --port "$PORT" --ctx "$CTX" --kv "$KV" \
    --cache-ram-mb "$CACHE_RAM_MB" --cache-slots "$CACHE_SLOTS" \
    "${EXTRA_ARGS[@]}" "$@" >>"$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"

echo "Waiting for /health on port $PORT (PID $(cat "$PID_FILE"))..."
for i in $(seq 1 180); do
    if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
        echo "Server exited prematurely! Tail of $LOG_FILE:" >&2
        tail -n 30 "$LOG_FILE" >&2
        exit 1
    fi
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        echo "Ready!"
        tail -n 5 "$LOG_FILE"
        exit 0
    fi
    sleep 1
done
echo "Timed out waiting for /health" >&2
exit 1
