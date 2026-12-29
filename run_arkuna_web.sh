#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ -z "${ROCM_PATH:-}" ]]; then
    if [[ -d "$SCRIPT_DIR/../rocm-10.2" ]]; then
        export ROCM_PATH="$SCRIPT_DIR/../rocm-10.2"
    else
        export ROCM_PATH="/opt/rocm"
    fi
fi
export HIP_PATH="$ROCM_PATH"
export PATH="$ROCM_PATH/bin:${PATH:-}"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib64:${LD_LIBRARY_PATH:-}"

# R9700 (gfx1201 / MES) low-latency serving defaults
unset HSA_OVERRIDE_GFX_VERSION
export HIP_FORCE_DEV_KERNARG="${HIP_FORCE_DEV_KERNARG:-1}"
export HSA_NO_SCRATCH_RECLAIM="${HSA_NO_SCRATCH_RECLAIM:-1}"

PORT="${PORT:-8096}"
DEVICE="${DEVICE:-}"
ARCH="${ARCH:-muse_glimmer}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-131072}"

# Detect TP > 1 from env or CLI flags to apply required Dual-R9700 PCIe/queue env vars
WANT_TP="${TP:-1}"
PREV=""
for tok in "$@"; do
    if [[ "$PREV" == "--tp" ]]; then
        WANT_TP="$tok"
        PREV=""
    elif [[ "$tok" == "--tp" ]]; then
        PREV="--tp"
    else
        PREV=""
    fi
done

if [[ "$WANT_TP" =~ ^[0-9]+$ && "$WANT_TP" -gt 1 ]]; then
    export HSA_FORCE_FINE_GRAIN_PCIE="${HSA_FORCE_FINE_GRAIN_PCIE:-1}"
    export GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-2}"
else
    export GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-1}"
fi

if [[ ! -x "$SCRIPT_DIR/build/arkuna_serve" ]]; then
    echo "[arkuna] Building arkuna_serve..."
    make build
fi

EXTRA_ARGS=()
if [[ -n "$DEVICE" ]]; then
    EXTRA_ARGS+=(--device "$DEVICE")
fi

exec node --experimental-transform-types "$SCRIPT_DIR/pi_extension/openai-server.ts" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --arch "$ARCH" \
    --max-seq-len "$MAX_SEQ_LEN" \
    "${EXTRA_ARGS[@]}" "$@"
