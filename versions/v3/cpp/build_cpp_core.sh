#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
V3_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_SO="$V3_DIR/wp3_live/_wp3_cpp_core$(python3-config --extension-suffix)"

PY_INC="$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')"
PB_INC="$(python3 -c 'import pybind11; print(pybind11.get_include())' 2>/dev/null || echo /usr/include)"

# -ffp-contract=off: no FMA contraction, so every kernel stays bit-exact with the NumPy reference.
# WP3_CPP_MARCH=native (opt-in) lets GCC use AVX2 for the cloud kernels; the default build is portable x86-64.
MARCH_FLAGS=""
if [[ -n "${WP3_CPP_MARCH:-}" ]]; then MARCH_FLAGS="-march=${WP3_CPP_MARCH}"; fi
# Hardware FMA for the explicit std::fma calls that reproduce the BLAS kernel's rounding (no auto-contraction:
# -ffp-contract=off still applies). Without FMA hardware std::fma falls back to the exact but slower libm routine.
if grep -qw fma /proc/cpuinfo 2>/dev/null; then MARCH_FLAGS="$MARCH_FLAGS -mfma"; fi
# SSE4.1 turns floor/nearbyint into single instructions instead of libm calls; AVX2 widens the vector loops.
# IEEE results are identical either way (no fast-math, no contraction).
if grep -qw sse4_1 /proc/cpuinfo 2>/dev/null; then MARCH_FLAGS="$MARCH_FLAGS -msse4.1"; fi
if grep -qw avx2 /proc/cpuinfo 2>/dev/null; then MARCH_FLAGS="$MARCH_FLAGS -mavx2"; fi
SRCS=("$SCRIPT_DIR/wp3_cpp_core.cpp" "$SCRIPT_DIR/wp3_policy_kernels.cpp" "$SCRIPT_DIR/wp3_cloud_kernels.cpp")
echo "[wp3_cpp_core] compiling ${SRCS[*]} -> $OUT_SO"
g++ -O3 -std=c++17 -fPIC -shared -Wall -Wextra -ffp-contract=off -fno-math-errno -fno-trapping-math -pthread $MARCH_FLAGS \
    -I"$PY_INC" -I"$PB_INC" "${SRCS[@]}" -o "$OUT_SO"
echo "[wp3_cpp_core] built OK: $(ls -lh "$OUT_SO")"
