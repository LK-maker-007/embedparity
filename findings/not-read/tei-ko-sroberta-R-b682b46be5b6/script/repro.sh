#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CACHE="${CACHE:-$PWD/cache}" HF_HUB="${HF_HUB:-$HOME/.cache/huggingface/hub}"
trap 'docker rm -f embedparity-repro > /dev/null 2>&1 || true' EXIT
docker rm -f embedparity-repro > /dev/null 2>&1 || true
docker run -d --name embedparity-repro --cpuset-cpus 0-3 --memory 8g -p 127.0.0.1:41683:80 -v "$CACHE/tei:/data" ghcr.io/huggingface/text-embeddings-inference:cpu-1.10.1@sha256:65757d88b73e0a897d63716e4069116e90789b3dd7524dab420133f175e3718f --model-id jhgan/ko-sroberta-multitask --revision 8fca7c9c98c26599be0e14b9916b11a756a26f19 --dtype float16
until curl -sf http://127.0.0.1:41683/health > /dev/null; do sleep 2; done
curl -s http://127.0.0.1:41683/embed -H 'Content-Type: application/json' -d @request-0.json > reply-0.json
