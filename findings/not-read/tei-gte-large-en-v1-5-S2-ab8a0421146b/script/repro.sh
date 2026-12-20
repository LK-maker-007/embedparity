#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CACHE="${CACHE:-$PWD/cache}" HF_HUB="${HF_HUB:-$HOME/.cache/huggingface/hub}"
trap 'docker rm -f embedparity-repro-gpu > /dev/null 2>&1 || true' EXIT
docker rm -f embedparity-repro-gpu > /dev/null 2>&1 || true
docker run -d --name embedparity-repro-gpu --gpus all -e NVIDIA_DISABLE_REQUIRE=1 -p 127.0.0.1:34413:80 -v "$CACHE/tei/gpu:/data" ghcr.io/huggingface/text-embeddings-inference:89-1.10.1@sha256:03ac3b0267c70c205532c74123a2b5c88c2c5560807884f4642e5b433bf4147a --model-id Alibaba-NLP/gte-large-en-v1.5 --revision 64398e609b86432f369a09219c102a3eaa1d3c9e
until curl -sf http://127.0.0.1:34413/health > /dev/null; do sleep 2; done
curl -s http://127.0.0.1:34413/embed -H 'Content-Type: application/json' -d @request-0.json > reply-0.json
curl -s http://127.0.0.1:34413/embed -H 'Content-Type: application/json' -d @request-1.json > reply-1.json
