#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
export CACHE="${CACHE:-$PWD/cache}" HF_HUB="${HF_HUB:-$HOME/.cache/huggingface/hub}"
trap 'docker rm -f embedparity-repro-cpu > /dev/null 2>&1 || true' EXIT
docker rm -f embedparity-repro-cpu > /dev/null 2>&1 || true
docker run --rm --cpuset-cpus 0-4 -v "$HF_HUB:/hub:ro" -v "$CACHE/llamacpp/cpu:/out" ghcr.io/ggml-org/llama.cpp:full-v1.2.0@sha256:e3db2e54fd94373e50a1a2b225a6b910a34006e5f670b37ab509bc90944ce1a7 --convert /hub/models--nomic-ai--nomic-embed-text-v1.5/snapshots/e9b6763023c676ca8431644204f50c2b100d9aab --outfile /out/nomic-embed-text-v1-5.gguf
docker run -d --name embedparity-repro-cpu --cpuset-cpus 0-4 -p 127.0.0.1:57561:8080 -v "$CACHE/llamacpp/cpu:/models:ro" ghcr.io/ggml-org/llama.cpp:server-v1.2.0@sha256:e3f7294ef852457f7eaebcd34bf021e26a5d3433d5f8f01183787debd3e109ca -m /models/nomic-embed-text-v1-5.gguf --embedding --host 0.0.0.0 --port 8080 -ub 2048 -b 2048
until curl -sf http://127.0.0.1:57561/health > /dev/null; do sleep 2; done
curl -s --max-time 600 -o reply-0.json -w '%{http_code}' http://127.0.0.1:57561/v1/embeddings -H 'Content-Type: application/json' -d @request-0.json > status.txt || true
docker inspect --format '{{json .State}}' embedparity-repro-cpu > state.json 2>/dev/null || true
curl -s --max-time 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:57561/health > health.txt || true
docker logs embedparity-repro-cpu > server.log 2>&1 || true
