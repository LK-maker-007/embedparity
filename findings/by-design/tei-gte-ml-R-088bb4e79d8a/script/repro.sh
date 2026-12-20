#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CACHE="${CACHE:-$PWD/cache}" HF_HUB="${HF_HUB:-$HOME/.cache/huggingface/hub}"
trap 'docker rm -f embedparity-repro-gpu > /dev/null 2>&1 || true' EXIT
docker rm -f embedparity-repro-gpu > /dev/null 2>&1 || true
docker run -d --name embedparity-repro-gpu --gpus all -e NVIDIA_DISABLE_REQUIRE=1 -p 127.0.0.1:36205:80 -v "$CACHE/tei/gpu:/data" ghcr.io/huggingface/text-embeddings-inference:89-1.10.1@sha256:03ac3b0267c70c205532c74123a2b5c88c2c5560807884f4642e5b433bf4147a --model-id Alibaba-NLP/gte-multilingual-base --revision 6dde5e2ebcac02a5459a3cf310346901fa1dc8ff
until curl -sf http://127.0.0.1:36205/health > /dev/null; do sleep 2; done
curl -s http://127.0.0.1:36205/embed -H 'Content-Type: application/json' -d @request-0.json > reply-0.json
