#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CACHE="${CACHE:-$PWD/cache}" HF_HUB="${HF_HUB:-$HOME/.cache/huggingface/hub}"
trap 'docker rm -f embedparity-repro > /dev/null 2>&1 || true' EXIT
docker rm -f embedparity-repro > /dev/null 2>&1 || true
docker run --rm --cpuset-cpus 0-3 --memory 8g -v "$HF_HUB:/hub:ro" -v "$CACHE/llamacpp:/out" ghcr.io/ggml-org/llama.cpp:full-v1.2.0@sha256:e3db2e54fd94373e50a1a2b225a6b910a34006e5f670b37ab509bc90944ce1a7 --convert /hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/8b3219a92973c328a8e22fadcfa821b5dc75636a --outfile /out/minilm-l6.gguf
docker run -d --name embedparity-repro --cpuset-cpus 0-3 --memory 8g -p 127.0.0.1:51905:8080 -v "$CACHE/llamacpp:/models:ro" ghcr.io/ggml-org/llama.cpp:server-v1.2.0@sha256:e3f7294ef852457f7eaebcd34bf021e26a5d3433d5f8f01183787debd3e109ca -m /models/minilm-l6.gguf --embedding --host 0.0.0.0 --port 8080 -ub 512 -b 512 --ctx-size 64
until curl -sf http://127.0.0.1:51905/health > /dev/null; do sleep 2; done
curl -s http://127.0.0.1:51905/v1/embeddings -H 'Content-Type: application/json' -d @request-0.json > reply-0.json
docker rm -f embedparity-repro > /dev/null 2>&1 || true
docker run --rm --cpuset-cpus 0-3 --memory 8g -v "$HF_HUB:/hub:ro" -v "$CACHE/llamacpp:/out" ghcr.io/ggml-org/llama.cpp:full-v1.2.0@sha256:e3db2e54fd94373e50a1a2b225a6b910a34006e5f670b37ab509bc90944ce1a7 --convert /hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/8b3219a92973c328a8e22fadcfa821b5dc75636a --outfile /out/minilm-l6.gguf
docker run -d --name embedparity-repro --cpuset-cpus 0-3 --memory 8g -p 127.0.0.1:59193:8080 -v "$CACHE/llamacpp:/models:ro" ghcr.io/ggml-org/llama.cpp:server-v1.2.0@sha256:e3f7294ef852457f7eaebcd34bf021e26a5d3433d5f8f01183787debd3e109ca -m /models/minilm-l6.gguf --embedding --host 0.0.0.0 --port 8080 -ub 512 -b 512
until curl -sf http://127.0.0.1:59193/health > /dev/null; do sleep 2; done
curl -s http://127.0.0.1:59193/v1/embeddings -H 'Content-Type: application/json' -d @request-1.json > reply-1.json
