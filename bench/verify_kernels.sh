#!/usr/bin/env bash
set -euo pipefail
out=build/verify
mkdir -p "$out"
compiler=$(sed -n 's/^CMAKE_HIP_COMPILER:[A-Z]*=//p' build/CMakeCache.txt)
git show "${REF:-3ac0468}:src/kernels/fq4_gemm.hip" >"$out/reference.hip"
flags=(-Iinclude -O3 -std=c++20 --offload-arch=gfx1101 --offload-arch=gfx1200)
"$compiler" "${flags[@]}" -Dlaunch_quantize_act_i8=reference_quant \
    -Dlaunch_rmsnorm_act_i8=reference_norm -Dlaunch_swiglu_act_i8=reference_swiglu \
    -Dlaunch_fq4_gemm_f32=reference_gemv -Dlaunch_fq4_gemm_f16=reference_half \
    -Dlaunch_verify_projections=reference_proj \
    -c "$out/reference.hip" -o "$out/reference.o"
# Original per-matrix references such as 412891b predate the grouped kernel.
if grep -q 'void launch_verify_projections(' "$out/reference.hip"; then
    flags+=(-DHAVE_REFERENCE_PROJ)
fi
"$compiler" "${flags[@]}" -x hip -c bench/verify_kernels.cpp -o "$out/check.o"
"$compiler" "${flags[@]}" --hip-link "$out/check.o" "$out/reference.o" \
    build/CMakeFiles/museglimmer-hip.dir/src/kernels/fq4_gemm.hip.o -o "$out/check"
if [[ ${BUILD_ONLY:-0} != 1 ]]; then "$out/check"; fi
