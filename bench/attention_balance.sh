#!/usr/bin/env bash
set -euo pipefail
mkdir -p build/balance
compiler=$(sed -n 's/^CMAKE_HIP_COMPILER:FILEPATH=//p' build/CMakeCache.txt)
flags=(-Iinclude -O3 -std=c++20 --offload-arch=gfx1101 --offload-arch=gfx1200)
"$compiler" "${flags[@]}" -x hip -c bench/attention_balance.cpp -o build/balance/attention.o
"$compiler" "${flags[@]}" --hip-link build/balance/attention.o \
    build/CMakeFiles/museglimmer-hip.dir/src/kernels/glimmer_ops.hip.o -o build/balance/attention
if [[ ${BUILD_ONLY:-0} != 1 ]]; then build/balance/attention; fi
