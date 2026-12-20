#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CACHE="${CACHE:-$PWD/cache}" HF_HUB="${HF_HUB:-$HOME/.cache/huggingface/hub}"
trap 'docker rm -f embedparity-repro > /dev/null 2>&1 || true' EXIT
docker rm -f embedparity-repro > /dev/null 2>&1 || true
docker run -d --name embedparity-repro --gpus all -p 127.0.0.1:45689:8000 --ipc=host -v "$CACHE/hf:/root/.cache/huggingface" docker.io/vllm/vllm-openai:v0.35.0@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56 intfloat/multilingual-e5-large --revision ab10c1a7f42e74530fe7ae5be82e6d4f11a719eb --gpu-memory-utilization 0.55 --dtype float32
until curl -sf http://127.0.0.1:45689/health > /dev/null; do sleep 2; done
curl -s http://127.0.0.1:45689/v1/embeddings -H 'Content-Type: application/json' -d @request-0.json > reply-0.json
