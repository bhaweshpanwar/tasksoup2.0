#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

pip install -q "soup-cli[train]==0.78.0" "fastapi==0.115.6" "uvicorn==0.34.0"
pip uninstall -y torchao >/dev/null 2>&1 || true

MODEL_DIR="$SCRIPT_DIR/model_cache"
if [ ! -f "$MODEL_DIR/config.json" ]; then
  python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B', local_dir='$MODEL_DIR')"
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec python3 -u "$SCRIPT_DIR/server.py" \
  --model "$MODEL_DIR" \
  --model-name "Qwen/Qwen3-0.6B" \
  --host 127.0.0.1 \
  --port 8000 \
  --work-dir "$SCRIPT_DIR/work"
