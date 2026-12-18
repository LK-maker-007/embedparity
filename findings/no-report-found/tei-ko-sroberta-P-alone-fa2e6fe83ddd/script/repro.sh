#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CACHE="${CACHE:-$PWD/cache}" HF_HUB="${HF_HUB:-$HOME/.cache/huggingface/hub}"
trap 'docker rm -f embedparity-repro > /dev/null 2>&1 || true' EXIT
docker rm -f embedparity-repro > /dev/null 2>&1 || true
docker run -d --name embedparity-repro --cpuset-cpus 0-3 --memory 8g -p 127.0.0.1:35331:80 -v "$CACHE/tei:/data" -v "$CACHE/local/ko-sroberta-without-exports:/model:ro" ghcr.io/huggingface/text-embeddings-inference:cpu-1.10.1@sha256:65757d88b73e0a897d63716e4069116e90789b3dd7524dab420133f175e3718f --model-id /model
until curl -sf http://127.0.0.1:35331/health > /dev/null; do sleep 2; done
curl -s http://127.0.0.1:35331/embed -H 'Content-Type: application/json' -d @request-0.json > reply-0.json
