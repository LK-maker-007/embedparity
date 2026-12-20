#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CACHE="${CACHE:-$PWD/cache}" HF_HUB="${HF_HUB:-$HOME/.cache/huggingface/hub}"
trap 'docker rm -f embedparity-repro-cpu > /dev/null 2>&1 || true' EXIT
docker rm -f embedparity-repro-cpu > /dev/null 2>&1 || true
docker run -d --name embedparity-repro-cpu --cpuset-cpus 0-3 --memory 8g -p 127.0.0.1:46649:80 -v "$CACHE/tei/cpu:/data" ghcr.io/huggingface/text-embeddings-inference:cpu-1.10.1@sha256:65757d88b73e0a897d63716e4069116e90789b3dd7524dab420133f175e3718f --model-id sentence-transformers/distiluse-base-multilingual-cased-v1 --revision 826fee3d516ebb14987355af373f5b69101c7006
until curl -sf http://127.0.0.1:46649/health > /dev/null; do sleep 2; done
curl -s http://127.0.0.1:46649/embed -H 'Content-Type: application/json' -d @request-0.json > reply-0.json
