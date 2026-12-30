#!/usr/bin/env bash
# Run from the repository root with both GPUs free.
set -euo pipefail
model="${MODEL_DIR:-$HOME/ngram/Muse-Glimmer-1.5-30B-INT4}"
out="${RESULT_DIR:-build/perf}"
mkdir -p "$out"
export MUSE_PROFILE_DF2=1
unset MUSE_FFN_GPU0 MUSE_GEMV_WAVES MUSE_DF_GRAPH
run_case() {
    build/museglimmer-hip "$model" --dflash "${DFLASH_DIR:-$model-assistant}" \
        --ctx 65536 --kv fq4 --temp 0 --gen 192 \
        --prompt 'Write a comprehensive Python implementation of a red black tree with insertion, deletion, tests and detailed comments.\n' \
        >"$out/$1.log" 2>&1
    grep -E 'DF2 n=|stats:' "$out/$1.log"
}
run_case default
MUSE_DF_GRAPH=1 run_case graph
for waves in 4,4 2,4 4,2 8,4 4,8 2,2 1,1 8,8; do
    MUSE_GEMV_WAVES=$waves run_case "waves-$waves"
done
for rows in 12544 12288 12032 11776; do
    MUSE_FFN_GPU0=$rows run_case "ffn-$rows"
done
