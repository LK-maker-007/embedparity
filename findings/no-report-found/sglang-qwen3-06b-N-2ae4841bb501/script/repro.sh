#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CACHE="${CACHE:-$PWD/cache}" HF_HUB="${HF_HUB:-$HOME/.cache/huggingface/hub}"
trap 'docker rm -f embedparity-repro > /dev/null 2>&1 || true' EXIT
docker rm -f embedparity-repro > /dev/null 2>&1 || true
docker run -d --name embedparity-repro --gpus all -p 127.0.0.1:51031:30000 --ipc=host --shm-size 32g -v "$CACHE/hf:/root/.cache/huggingface" docker.io/lmsysorg/sglang:v1.0.0@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97 python3 -m sglang.launch_server --model-path Qwen/Qwen3-Embedding-0.6B --revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 --is-embedding --allow-auto-truncate --host 0.0.0.0 --port 30000 --mem-fraction-static 0.55 --dtype float16 --dtype bfloat16
until curl -sf http://127.0.0.1:51031/health > /dev/null; do sleep 2; done
curl -s http://127.0.0.1:51031/v1/embeddings -H 'Content-Type: application/json' -d @request-0.json > reply-0.json
