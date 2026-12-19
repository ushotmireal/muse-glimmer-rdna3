#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
mode=${1:-adaptive}
case "$mode" in
    fixed) export MUSE_ADAPT=0 ;;
    adaptive) export MUSE_ADAPT=1 AD_PERIOD=16 AD_SHAPE=1 ;;
    *) echo 'usage: ./serve.sh [fixed|adaptive]' >&2; exit 2 ;;
esac
: "${MODEL_DIR:?Set MODEL_DIR to the directory containing the three GGUFs}"
bin="$root/work/$mode/build/bin"
export ROCM_PATH=${ROCM_PATH:-/opt/rocm/core-10.0}
export LD_LIBRARY_PATH="$bin:$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HIP_VISIBLE_DEVICES=0,1 GGML_HIP_AR_QUEUE=1 OMP_NUM_THREADS=8
export GGML_CUDA_P2P=1 MUSE_PREFILL_P2P=1 MUSE_TG_P2P=1
export MUSE_DF_GRAPH=1 MUSE_DF16=1 MUSE_W16=108
cd "$MODEL_DIR"
exec "$bin/llama-server" \
    -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --alias Muse-Glimmer-1.5-30B \
    --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
    --spec-type draft-dflash2 --spec-draft-n-max 15 --spec-draft-device ROCm0 \
    --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --mmproj-offload --mmproj-device ROCm1 --image-max-tokens 4096 \
    -sm tensor -ts 1,1 -ngl 999 -ngld 999 --fit off -c 262144 -np 1 -fa on \
    -ctk f16 -ctv f16 -ctkd f16 -ctvd f16 -b 2048 -ub 1024 -t 8 --jinja --cache-prompt \
    --cache-ram 0 --sleep-idle-seconds -1 --offline --no-ui --no-slots \
    --host 127.0.0.1 --port "${PORT:-8000}"
