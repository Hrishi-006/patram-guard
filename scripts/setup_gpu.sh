#!/usr/bin/env bash
# Day-1 setup on a GPU machine (24 GB+ VRAM, e.g. L4 / A10 / A100 / 4090).
# Prerequisite: accept the access conditions at https://huggingface.co/bharatgenai/Patram1.5-7B
# and export HF_TOKEN=... (a read token from your Hugging Face account).
set -euo pipefail

if [ -z "${HF_TOKEN:-}" ]; then
  echo "Set HF_TOKEN first (export HF_TOKEN=hf_...)"; exit 1
fi

python -m pip install -U pip
python -m pip install -e ".[gpu,data,demo,dev]"

# ~16 GB download: weights + the vLLM patch + official examples
hf download bharatgenai/Patram1.5-7B --local-dir ./Patram1.5-7B --token "$HF_TOKEN"

echo
echo "Downloaded. Next:"
echo "  1. Read the official prompt templates:  less Patram1.5-7B/examples/hf_examples.py Patram1.5-7B/examples/vllm_examples.py"
echo "     and update patram_guard/prompts.py + HFBackend._build_messages to match."
echo "  2. Start the patched vLLM server (GPU 0, port 8000):"
echo "       bash ./Patram1.5-7B/vllm_patch/launch_vllm.sh 0 8000 ./Patram1.5-7B"
echo "  3. Smoke test:  python scripts/smoke_test.py --backend vllm   (or --backend hf)"
echo "  4. Pin the model commit in configs/eval.yaml:  git -C Patram1.5-7B log -1 --format=%H  (or check the HF page)"
