#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CACHE="${CACHE:-$PWD/cache}" HF_HUB="${HF_HUB:-$HOME/.cache/huggingface/hub}"
trap 'docker rm -f embedparity-repro > /dev/null 2>&1 || true' EXIT
docker rm -f embedparity-repro > /dev/null 2>&1 || true
docker run -d --name embedparity-repro --cpuset-cpus 0-3 --memory 8g -p 127.0.0.1:48373:80 -v "$CACHE/tei:/data" ghcr.io/huggingface/text-embeddings-inference:cpu-1.10.1@sha256:65757d88b73e0a897d63716e4069116e90789b3dd7524dab420133f175e3718f --model-id sentence-transformers/all-MiniLM-L6-v2 --revision 8b3219a92973c328a8e22fadcfa821b5dc75636a --pooling cls
until curl -sf http://127.0.0.1:48373/health > /dev/null; do sleep 2; done
curl -s http://127.0.0.1:48373/embed -H 'Content-Type: application/json' -d @request-0.json > reply-0.json
docker rm -f embedparity-repro > /dev/null 2>&1 || true
docker run -d --name embedparity-repro --cpuset-cpus 0-3 --memory 8g -p 127.0.0.1:42127:80 -v "$CACHE/tei:/data" ghcr.io/huggingface/text-embeddings-inference:cpu-1.10.1@sha256:65757d88b73e0a897d63716e4069116e90789b3dd7524dab420133f175e3718f --model-id sentence-transformers/all-MiniLM-L6-v2 --revision 8b3219a92973c328a8e22fadcfa821b5dc75636a
until curl -sf http://127.0.0.1:42127/health > /dev/null; do sleep 2; done
curl -s http://127.0.0.1:42127/embed -H 'Content-Type: application/json' -d @request-1.json > reply-1.json
