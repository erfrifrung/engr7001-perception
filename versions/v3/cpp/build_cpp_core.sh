#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
V3_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_SO="$V3_DIR/wp3_live/_wp3_cpp_core$(python3-config --extension-suffix)"

PY_INC="$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')"
PB_INC="$(python3 -c 'import pybind11; print(pybind11.get_include())' 2>/dev/null || echo /usr/include)"

echo "[wp3_cpp_core] compiling $SCRIPT_DIR/wp3_cpp_core.cpp -> $OUT_SO"
g++ -O3 -std=c++17 -fPIC -shared -Wall -Wextra     -I"$PY_INC" -I"$PB_INC"     "$SCRIPT_DIR/wp3_cpp_core.cpp"     -o "$OUT_SO"
echo "[wp3_cpp_core] built OK: $(ls -lh "$OUT_SO")"
