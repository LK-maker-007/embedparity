#!/usr/bin/env bash
# Pulls every pinned TEI image at once, retrying each pull, and refuses unless each image is at its pin
set -uo pipefail

usage="usage: session/images.sh IMAGES_JSON LOG_DIR TAG..."
pins="${1:?$usage}"
log_dir="${2:?$usage}"
shift 2
tags=("$@")
image="ghcr.io/huggingface/text-embeddings-inference"
delay="${IMAGES_RETRY_DELAY:-15}"
mkdir -p "$log_dir"

# ghcr.io can reset a connection mid-layer and docker pull does not retry, so each tag gets five attempts
pull() {
    local tag="$1" log="$log_dir/pull-images-$1.log" digest attempt
    digest="$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$pins" "$tag")" \
        || return 1
    for attempt in 1 2 3 4 5; do
        if docker pull "$image@$digest" >> "$log" 2>&1; then
            docker tag "$(docker image inspect --format '{{.Id}}' "$image@$digest")" "$image:cpu-$tag" >> "$log" 2>&1 \
                || return 1
            if docker image inspect --format '{{json .RepoDigests}}' "$image:cpu-$tag" | grep -qF "$digest"; then
                echo "image cpu-$tag at $digest" >> "$log"
                return 0
            fi
            echo "cpu-$tag is not at $digest" >> "$log"
            return 1
        fi
        echo "$(date -u +%FT%TZ) pull of cpu-$tag failed, attempt $attempt of 5" >> "$log"
        if [ "$attempt" -lt 5 ]; then
            sleep "$delay"
        fi
    done
    return 1
}

pids=()
for tag in "${tags[@]}"; do
    : > "$log_dir/pull-images-$tag.log"
    pull "$tag" &
    pids+=("$!")
done
failed=()
for i in "${!tags[@]}"; do
    wait "${pids[$i]}" || failed+=("${tags[$i]}")
done
for tag in "${tags[@]}"; do
    echo "== $tag"
    cat "$log_dir/pull-images-$tag.log"
done
if [ "${#failed[@]}" -gt 0 ]; then
    echo "refusing: an image did not pull at its pin: ${failed[*]}"
    exit 1
fi
echo "all ${#tags[@]} images at their pins"
