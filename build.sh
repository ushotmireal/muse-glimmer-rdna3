#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-adaptive}
case "$mode" in fixed|adaptive) ;; *) echo 'usage: ./build.sh [fixed|adaptive]' >&2; exit 2;; esac
rev=$(cat UPSTREAM)
src="$PWD/work/$mode/llama.cpp"
out="$PWD/work/$mode/build"
mkdir -p "$PWD/work/$mode"
if [[ ! -d "$src/.git" ]]; then
    git init -q "$src"
    git -C "$src" remote add origin https://github.com/ggml-org/llama.cpp.git
fi
if ! git -C "$src" cat-file -e "$rev^{commit}" 2>/dev/null; then
    git -C "$src" fetch --depth=1 origin "$rev"
fi
if ! git -C "$src" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$src" checkout -q --detach "$rev"
fi
[[ $(git -C "$src" rev-parse HEAD) == "$rev" ]] || { echo "Unexpected checkout in $src" >&2; exit 1; }
patch_one() {
    if git -C "$src" apply --check "$1" 2>/dev/null; then
        git -C "$src" apply "$1"
    elif ! git -C "$src" apply --reverse --check "$1" 2>/dev/null; then
        echo "Patch conflict in $src. Use a clean work tree." >&2
        exit 1
    fi
}
if [[ "$mode" == adaptive ]] && (cd "$src" && sha256sum -c --status ../../../patched.sha256 2>/dev/null); then
    echo 'Adaptive source already verified'
else
    patch_one "$PWD/patches/01-tp2-p2p-fixed15.patch"
    if [[ "$mode" == adaptive ]]; then
        patch_one "$PWD/patches/02-adaptive-rdna3.patch"
    fi
fi
if [[ "$mode" == adaptive ]]; then
    (cd "$src" && sha256sum -c ../../../patched.sha256)
fi
export ROCM_PATH=${ROCM_PATH:-/opt/rocm/core-10.0}
export PATH="$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$PATH"
export CC="$ROCM_PATH/lib/llvm/bin/clang" CXX="$ROCM_PATH/lib/llvm/bin/clang++" HIPCXX="$ROCM_PATH/lib/llvm/bin/clang"
cmake -S "$src" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$ROCM_PATH" -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 \
    -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DGGML_HIP_MMQ_MFMA=ON -DGGML_HIP_GRAPHS=ON \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DGGML_CUDA_FA_QUANTS='f16-f16;q4_1-q4_1;q8_0-q8_0;bf16-bf16'
cmake --build "$out" --target llama-server --parallel "${JOBS:-4}"
