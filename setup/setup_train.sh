#!/usr/bin/env bash
# One-time setup for GRPO training on a fresh Linux GPU box (80 GB GPU recommended: H100 / A100 80GB).
# Usage: bash setup_train.sh          (MODELS=openbmb/MiniCPM5-1B bash setup_train.sh to fetch one model only)
set -euo pipefail

nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
df -h . | tail -1

rm -rf .venv
uv venv -q --python 3.12 .venv 2>/dev/null || python3 -m venv .venv
source .venv/bin/activate
if command -v uv >/dev/null 2>&1; then PIP="uv pip install -q"; else pip install -q --upgrade pip; PIP="pip install -q"; fi

# vLLM brings a matching PyTorch. TRL runs GRPO and drives vLLM inside the same process ("colocate").
# Pinned to the versions verified on an A100 on 2026-12-15 (torch 2.14.0+cu130 comes with this vLLM; needs a driver
# that supports CUDA 13). A newer release could change behaviour mid-project.
$PIP "vllm==0.35.0" "transformers==5.25.1" "trl==1.20.0" accelerate datasets tensorboard pandas "huggingface_hub[cli]"

python - <<'EOF'
import torch, vllm, transformers, trl
assert (vllm.__version__, transformers.__version__, trl.__version__) == ("0.35.0", "5.25.1", "1.20.0"), "version drift"
x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16); (x @ x).sum().item()
print(f"OK gpu={torch.cuda.get_device_name()} torch={torch.__version__} vllm={vllm.__version__} "
      f"transformers={transformers.__version__} trl={trl.__version__}")
EOF

# Set HF_TOKEN first if you have one: anonymous downloads get throttled.
for m in ${MODELS:-openbmb/MiniCPM5-1B openbmb/MiniCPM5-1B-SFT}; do
  echo "downloading $m"; hf download "$m" --exclude "*.gguf" --exclude "*.onnx" --exclude "*.pth" >/dev/null
done

python grpo/prepare_train_data.py
python core/test_grading.py
python core/test_reward.py
echo "Setup done. Pilot: tmux new -s train 'bash run_train.sh pilot 2>&1 | tee runs/pilot.log'"
