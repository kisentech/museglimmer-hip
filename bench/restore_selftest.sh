#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-./Muse-Glimmer-1.5-30B-INT4}"
DFLASH_DIR="${DFLASH_DIR-./Muse-Glimmer-1.5-30B-INT4-assistant}"
BIN="$DIR/build/museglimmer-hip"
REPS="${1:-50}"

if [ ! -x "$BIN" ]; then
    echo "Binary not found: $BIN" >&2
    exit 1
fi

# Background memory-churn helper (allocates & frees 200-500 MB in a loop)
python3 - <<'PY' &
import os, random, time
try:
    while True:
        mb = random.randint(200, 500)
        b = bytearray(mb * 1024 * 1024)
        for off in range(0, len(b), 4096 * 64):
            b[off] = 1
        del b
        time.sleep(0.1)
except KeyboardInterrupt:
    pass
PY
CHURN_PID=$!
trap 'kill "$CHURN_PID" 2>/dev/null || true' EXIT

EXTRA=()
if [ -n "$DFLASH_DIR" ]; then
    EXTRA+=(--dflash "$DFLASH_DIR")
fi

SINCE="$(date '+%Y-%m-%d %H:%M:%S')"
for N in 605 16668 146478; do
    echo "=== restore selftest N=$N K=$REPS ==="
    "$BIN" "$MODEL_DIR" --ctx 1048576 --kv fq4 --vision "${EXTRA[@]}" --selftest-restore "${N},${REPS}"
done

kill "$CHURN_PID" 2>/dev/null || true
wait "$CHURN_PID" 2>/dev/null || true

echo "=== kernel fault check since $SINCE ==="
if journalctl -k -b 0 --since "$SINCE" --no-pager 2>/dev/null | grep -iE 'page fault|GPU fault|GCVM_L2_PROTECTION_FAULT|ring.*timeout'; then
    echo "FAIL: kernel fault detected!" >&2
    exit 1
fi
echo "PASS: no kernel faults."
