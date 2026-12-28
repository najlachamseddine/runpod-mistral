#!/usr/bin/env bash
# Serve Qwen3.8-27B-FP8 with vLLM on the Runpod pod.
# Safe to run after pod stop/restart/migration: reinstalls packages if needed,
# sets the HF cache to the network volume, and starts the server in tmux.
#
# Usage (on the pod):
#   bash serve.sh          # full setup + serve
#   bash serve.sh --skip-install   # packages already installed, just serve
set -euo pipefail

MODEL="Qwen/Qwen3.8-27B-FP8"
PORT=8000
TMUX_SESSION="vllm"

# --- 1. HF cache on the persistent network volume -------------------------
export HF_HOME=/workspace/.cache/huggingface
export HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p "$HF_HOME"

# --- 1b. Restore SSH authorized_keys from the volume (survives restart/migration)
if [[ -f /workspace/authorized_keys ]]; then
    mkdir -p ~/.ssh
    cp /workspace/authorized_keys ~/.ssh/authorized_keys
    chmod 700 ~/.ssh
    chmod 600 ~/.ssh/authorized_keys
    echo "[serve.sh] Restored ~/.ssh/authorized_keys from volume"
else
    echo "[serve.sh] No /workspace/authorized_keys found — after adding your key, persist it with:"
    echo "           cp ~/.ssh/authorized_keys /workspace/authorized_keys"
fi

# --- 2. Packages (lost on every pod restart) --------------------------------
if [[ "${1:-}" != "--skip-install" ]]; then
    if ! python -c "import vllm" 2>/dev/null; then
        echo "[serve.sh] Installing pinned environment..."
        # Prefer the repo's requirements file if present (uploaded to /workspace or cloned)
        REQ="/workspace/requirements-pod.txt"
        if [[ -f "$REQ" ]]; then
            pip install --quiet --ignore-installed PyJWT -r "$REQ"
        else
            pip install --quiet --ignore-installed PyJWT \
                "torch==2.14.0" "triton==3.8.0" \
                "vllm==0.36.0" "unsloth==2026.12.16" "trl==1.20.0" "peft==0.22.0" \
                "accelerate==1.16.0" "bitsandbytes==0.51.0" "xformers==0.0.36" \
                "huggingface-hub>=2.4,<3.0" "transformers==5.18.0" "typer<0.29" \
                "fsspec==2026.2.0" "setuptools<81,>=78.1.1" "datasets>=4.9.0" "hf_transfer"
        fi
    else
        echo "[serve.sh] vllm already installed, skipping (use without --skip-install to force)"
    fi
fi

# --- 3. Sanity checks -------------------------------------------------------
python - <<'EOF'
import torch
assert torch.cuda.is_available(), "CUDA not available!"
print(f"[serve.sh] torch {torch.__version__} on {torch.cuda.get_device_name(0)}")
EOF

if [[ ! -d "$HF_HOME/hub/models--Qwen--Qwen3.8-27B-FP8" ]]; then
    echo "[serve.sh] FP8 model not found in $HF_HOME — downloading..."
    hf download "$MODEL"
fi

# --- 4. Serve (in tmux so it survives SSH drops) -----------------------------
if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
    echo "[serve.sh] tmux session '$TMUX_SESSION' exists. Attach with: tmux attach -t $TMUX_SESSION"
    echo "[serve.sh] If the server is already running, test: curl -s localhost:$PORT/v1/models"
    exit 0
fi

echo "[serve.sh] Starting vLLM in tmux session '$TMUX_SESSION'..."
tmux new-session -d -s "$TMUX_SESSION" \
    "vllm serve $MODEL \
        --port $PORT \
        --max-model-len 32768 \
        --gpu-memory-utilization 0.90 \
        --max-num-seqs 200 \
        --enable-auto-tool-choice \
        --tool-call-parser qwen3_coder \
        2>&1 | tee /tmp/vllm.log"

echo "[serve.sh] Loading model (takes a few minutes). Watch with: tmux attach -t $TMUX_SESSION"
echo "[serve.sh] Waiting for server..."

for i in $(seq 1 120); do
    if curl -sf "http://localhost:$PORT/v1/models" > /dev/null 2>&1; then
        echo "[serve.sh] ✅ Server is up: http://localhost:$PORT"
        curl -s "http://localhost:$PORT/v1/models" | head -c 300
        echo
        exit 0
    fi
    # bail early if the process died (see /tmp/vllm.log)
    if ! pgrep -f "vllm serve" > /dev/null; then
        echo "[serve.sh] ❌ vLLM process died. Check: tail -50 /tmp/vllm.log"
        exit 1
    fi
    sleep 5
done

echo "[serve.sh] ❌ Timed out waiting for server. Check: tail -50 /tmp/vllm.log"
exit 1
