#!/usr/bin/env bash
# Build and run the decode-path micro-benchmark against the engine's compiled
# kernel objects (BUILD_DIR selects the build tree).
set -euo pipefail
BUILD_DIR="${BUILD_DIR:-build}"
compiler=$(sed -n 's/^CMAKE_HIP_COMPILER:[A-Z]*=//p' "$BUILD_DIR/CMakeCache.txt")
out="$BUILD_DIR/bench"
mkdir -p "$out"
flags=(-Iinclude -O3 -std=c++20 --offload-arch=gfx1101 --offload-arch=gfx1200)
"$compiler" "${flags[@]}" -x hip -c bench/ar_bench.cpp -o "$out/ar_bench.o"
"$compiler" "${flags[@]}" --hip-link "$out/ar_bench.o" \
    "$BUILD_DIR/CMakeFiles/museglimmer-hip.dir/src/kernels/glimmer_ops.hip.o" \
    "$BUILD_DIR/CMakeFiles/museglimmer-hip.dir/src/kernels/fq4_gemm.hip.o" -o "$out/ar_bench"
if [[ ${BUILD_ONLY:-0} != 1 ]]; then "$out/ar_bench" "$@"; fi
