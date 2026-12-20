#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CACHE="${CACHE:-$PWD/cache}" HF_HUB="${HF_HUB:-$HOME/.cache/huggingface/hub}"
trap 'docker rm -f embedparity-repro-cpu > /dev/null 2>&1 || true' EXIT
docker rm -f embedparity-repro-cpu > /dev/null 2>&1 || true
docker run -d --name embedparity-repro-cpu --cpuset-cpus 0-3 --memory 8g -p 127.0.0.1:40351:11434 -v "$CACHE/ollama:/root/.ollama" docker.io/ollama/ollama:0.40.22@sha256:d7edb5650ebf7affccf385e66c64dd65c73bb4d49b8d56f9d1250f5873ffcc06
until curl -sf http://127.0.0.1:40351/api/version > /dev/null; do sleep 2; done
curl -s http://127.0.0.1:40351/api/pull -d '{"model": "paraphrase-multilingual"}'
curl -s http://127.0.0.1:40351/api/embed -H 'Content-Type: application/json' -d @request-0.json > reply-0.json
