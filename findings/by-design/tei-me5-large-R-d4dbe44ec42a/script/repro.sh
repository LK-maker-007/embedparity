#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CACHE="${CACHE:-$PWD/cache}" HF_HUB="${HF_HUB:-$HOME/.cache/huggingface/hub}"
trap 'docker rm -f embedparity-repro > /dev/null 2>&1 || true' EXIT
docker rm -f embedparity-repro > /dev/null 2>&1 || true
docker run -d --name embedparity-repro --gpus all -p 127.0.0.1:59749:80 -v "$CACHE/tei:/data" ghcr.io/huggingface/text-embeddings-inference:89-1.10.1@sha256:03ac3b0267c70c205532c74123a2b5c88c2c5560807884f4642e5b433bf4147a --model-id intfloat/multilingual-e5-large --revision ab10c1a7f42e74530fe7ae5be82e6d4f11a719eb --dtype float32
until curl -sf http://127.0.0.1:59749/health > /dev/null; do sleep 2; done
curl -s http://127.0.0.1:59749/embed -H 'Content-Type: application/json' -d @request-0.json > reply-0.json
