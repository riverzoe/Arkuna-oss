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

unset HSA_OVERRIDE_GFX_VERSION
export GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-1}"
export HIP_FORCE_DEV_KERNARG="${HIP_FORCE_DEV_KERNARG:-1}"
export HSA_NO_SCRATCH_RECLAIM="${HSA_NO_SCRATCH_RECLAIM:-1}"
export ARKUNA_MUSE_LM_HEAD_QUANT="${ARKUNA_MUSE_LM_HEAD_QUANT:-rocmfp4}"

SOCK="${ARKUNA_SOCKET:-/tmp/arkuna_direct.sock}"
DEVICE="${DEVICE:-0}"
TP="${TP:-1}"
DEVICES="${DEVICES:-0,1}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-32768}"
MODELS_DIR="${ARKUNA_MODEL_DIR:-$SCRIPT_DIR/models}"
if [[ -z "${ARKUNA_MODEL_DIR:-}" && ! -f "$MODELS_DIR/muse_glimmer_15_30b_q2_3bit.r9700bin" && ! -f "$MODELS_DIR/muse_glimmer_15_30b_rocmfp4.r9700bin" ]]; then
    if [[ -f "$SCRIPT_DIR/../models/muse_glimmer_15_30b_q2_3bit.r9700bin" || -f "$SCRIPT_DIR/../models/muse_glimmer_15_30b_rocmfp4.r9700bin" ]]; then
        MODELS_DIR="$SCRIPT_DIR/../models"
    fi
fi
DEFAULT_MUSE_BIN="$MODELS_DIR/muse_glimmer_15_30b_q2_3bit.r9700bin"
if [[ ! -f "$DEFAULT_MUSE_BIN" ]]; then
    DEFAULT_MUSE_BIN="$MODELS_DIR/muse_glimmer_15_30b_rocmfp4.r9700bin"
fi
MODEL="${MODEL:-${ARKUNA_MODEL:-$DEFAULT_MUSE_BIN}}"
DEFAULT_MTP="$MODELS_DIR/Muse-Glimmer-1.5-30B-assistant/model.safetensors"
MTP="${MTP:-${ARKUNA_MTP:-}}"
if [[ -z "$MTP" && -f "$DEFAULT_MTP" ]]; then
    MTP="$DEFAULT_MTP"
fi

EXTRA_ARGS=()
if [[ "$TP" -gt 1 ]]; then
    export HSA_FORCE_FINE_GRAIN_PCIE="${HSA_FORCE_FINE_GRAIN_PCIE:-1}"
    export GPU_MAX_HW_QUEUES=2
    EXTRA_ARGS+=(--tp "$TP" --devices "$DEVICES")
else
    EXTRA_ARGS+=(--device "$DEVICE")
fi

SUPERVISE="${ARKUNA_SUPERVISE:-0}"
LOG_DIR="${ARKUNA_LOG_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/arkuna/logs}"
if [[ -n "$LOG_DIR" && "$LOG_DIR" != "off" ]]; then
    if mkdir -p "$LOG_DIR" 2>/dev/null; then
        DAEMON_LOG="$LOG_DIR/daemon_$(date +%Y-%m).log"
        exec 2> >(tee -a "$DAEMON_LOG" >&2)
        echo "[$(date -Iseconds)] [arkuna-muse-glimmer] Starting (model=$MODEL, mtp=$MTP, tp=$TP, devices=$DEVICES, max_seq_len=$MAX_SEQ_LEN, sock=$SOCK, supervise=$SUPERVISE)" >&2
    fi
fi

CMD=(
    "$SCRIPT_DIR/build/arkuna_serve"
    --arch muse_glimmer
    --model "$MODEL"
    "${EXTRA_ARGS[@]}"
    --max-seq-len "$MAX_SEQ_LEN"
    --unix-socket "$SOCK"
)
if [[ -n "$MTP" ]]; then
    CMD+=(--mtp "$MTP")
fi
CMD+=("$@")

if [[ "$SUPERVISE" != "1" ]]; then
    rm -f "$SOCK"
    exec "${CMD[@]}"
fi

CHILD_PID=""
STOP_REQUESTED=0
cleanup() {
    STOP_REQUESTED=1
    if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
        kill -TERM "$CHILD_PID" 2>/dev/null || true
        wait "$CHILD_PID" 2>/dev/null || true
    fi
    rm -f "$SOCK"
}
trap cleanup INT TERM

BACKOFF=1
while [[ "$STOP_REQUESTED" -eq 0 ]]; do
    rm -f "$SOCK"
    START_TS=$(date +%s)
    echo "[arkuna-supervisor] Starting arkuna_serve (muse_glimmer, tp=$TP) on $SOCK (max_seq_len=$MAX_SEQ_LEN)" >&2
    "${CMD[@]}" &
    CHILD_PID=$!
    set +e
    wait "$CHILD_PID"
    RC=$?
    set -e
    CHILD_PID=""
    if [[ "$STOP_REQUESTED" -ne 0 ]] || [[ "$RC" -eq 0 ]]; then
        echo "[arkuna-supervisor] arkuna_serve exited cleanly (rc=$RC)." >&2
        break
    fi
    UPTIME=$(( $(date +%s) - START_TS ))
    if [[ "$UPTIME" -ge 30 ]]; then
        BACKOFF=1
    fi
    echo "[arkuna-supervisor] arkuna_serve crashed (rc=$RC, uptime=${UPTIME}s). Restarting in ${BACKOFF}s..." >&2
    sleep "$BACKOFF"
    BACKOFF=$(( BACKOFF < 5 ? BACKOFF + 1 : 5 ))
done
