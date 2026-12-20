#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
export CACHE="${CACHE:-$PWD/cache}" HF_HUB="${HF_HUB:-$HOME/.cache/huggingface/hub}"
trap 'docker rm -f embedparity-repro-gpu > /dev/null 2>&1 || true' EXIT
docker rm -f embedparity-repro-gpu > /dev/null 2>&1 || true
docker run -d --name embedparity-repro-gpu --gpus all -e NVIDIA_DISABLE_REQUIRE=1 -p 127.0.0.1:50859:30000 --ipc=host --shm-size 32g -v "$CACHE/hf:/root/.cache/huggingface" docker.io/lmsysorg/sglang:v1.0.0@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97 python3 -m sglang.launch_server --model-path intfloat/multilingual-e5-large --revision ab10c1a7f42e74530fe7ae5be82e6d4f11a719eb --is-embedding --allow-auto-truncate --host 0.0.0.0 --port 30000 --mem-fraction-static 0.55
until curl -sf http://127.0.0.1:50859/health > /dev/null; do sleep 2; done
curl -s --max-time 600 -o reply-0.json -w '%{http_code}' http://127.0.0.1:50859/v1/embeddings -H 'Content-Type: application/json' -d @request-0.json > status.txt || true
docker inspect --format '{{json .State}}' embedparity-repro-gpu > state.json 2>/dev/null || true
curl -s --max-time 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:50859/health > health.txt || true
docker logs embedparity-repro-gpu > server.log 2>&1 || true
