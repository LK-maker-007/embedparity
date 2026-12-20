#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CACHE="${CACHE:-$PWD/cache}" HF_HUB="${HF_HUB:-$HOME/.cache/huggingface/hub}"
trap 'docker rm -f embedparity-repro-gpu > /dev/null 2>&1 || true' EXIT
docker rm -f embedparity-repro-gpu > /dev/null 2>&1 || true
docker run -d --name embedparity-repro-gpu --gpus all -e NVIDIA_DISABLE_REQUIRE=1 -p 127.0.0.1:53493:8000 --ipc=host -v "$CACHE/hf:/root/.cache/huggingface" docker.io/vllm/vllm-openai:v0.35.0@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56 nomic-ai/nomic-embed-text-v1.5 --revision e9b6763023c676ca8431644204f50c2b100d9aab --gpu-memory-utilization 0.55 --dtype bfloat16
until curl -sf http://127.0.0.1:53493/health > /dev/null; do sleep 2; done
curl -s http://127.0.0.1:53493/v1/embeddings -H 'Content-Type: application/json' -d @request-0.json > reply-0.json
