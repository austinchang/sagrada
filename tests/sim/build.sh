#!/usr/bin/env bash
# Builds the simulated device used by tests/test_hpu_path.py.
#
# The device itself is PyTorch's own sample accelerator ("OpenReg", BSD-3-Clause). It is fetched from the PyTorch
# repository at the tag that matches the installed torch and compiled directly with g++, which also works when torch
# is a CUDA build and no CUDA toolkit is present. Needs git, g++ 11 or newer and about two minutes.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
OUT="$PWD/_build"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
read -r TORCH_DIR VERSION PYINC EXT ABI < <("$PYTHON" - <<'PY'
import os, sysconfig, torch
print(os.path.dirname(torch.__file__), torch.__version__.split("+")[0], sysconfig.get_paths()["include"],
      sysconfig.get_config_var("EXT_SUFFIX"), int(torch.compiled_with_cxx11_abi()))
PY
)
mkdir -p "$OUT/obj"
if [[ ! -d "$OUT/pytorch" ]]; then
  git clone --quiet --depth 1 --filter=blob:none --sparse --branch "v$VERSION" https://github.com/pytorch/pytorch "$OUT/pytorch"
  git -C "$OUT/pytorch" sparse-checkout set test/cpp_extensions/open_registration_extension
fi
SRC="$OUT/pytorch/test/cpp_extensions/open_registration_extension/torch_openreg"
FLAGS=(-std=c++20 -O1 -fPIC -w "-D_GLIBCXX_USE_CXX11_ABI=$ABI" -DUSE_DISTRIBUTED=0
  "-I$SRC" "-I$SRC/csrc" "-I$SRC/third_party/openreg" "-I$TORCH_DIR/include" "-I$TORCH_DIR/include/torch/csrc/api/include" "-I$PYINC")
(cd "$SRC" && find third_party/openreg/csrc csrc torch_openreg/csrc -name '*.cpp' ! -path '*/distributed/*' ! -path '*/profiler/*') |
  sort | xargs -P "$(nproc)" -I{} bash -c '
    file="$1" out="$2" src="$3"; shift 3
    object="$out/obj/${file//\//_}.o"
    [[ -f "$object" ]] || { g++ "$@" -c "$src/$file" -o "$object.tmp" && mv "$object.tmp" "$object"; }' _ {} "$OUT" "$SRC" "${FLAGS[@]}"
gcc -fPIC -w "-I$PYINC" "-I$SRC" -c "$SRC/torch_openreg/csrc/stub.c" -o "$OUT/obj/stub.o"
g++ -shared -o "$OUT/_C$EXT" "$OUT"/obj/*.o "-L$TORCH_DIR/lib" -ltorch_cpu -ltorch_python -lc10 -ltorch "-Wl,-rpath,$TORCH_DIR/lib"
echo "built $OUT/_C$EXT"
