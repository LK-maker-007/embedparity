#!/usr/bin/env bash
# Pulls one engine's pinned images by digest, retrying each pull, and refuses unless each is present at its digest
set -uo pipefail

usage="usage: session/engine_images.sh PINS_JSON [PLACE:]ENGINE[,[PLACE:]ENGINE]"
pins="${1:?$usage}"
engines="${2:?$usage}"
delay="${IMAGES_RETRY_DELAY:-15}"
# hunt.json keeps each place's engines under where.<place> (box when none is named), phase3.json under engines;
# the laptop's leftovers run its own CPU images, which hunt.json keeps under box-cpu as well
refs="$(python3 -I -c 'import json, sys
pins = json.load(open(sys.argv[1]))
places = pins.get("where", {})
places.setdefault("box-cpu", places.get("laptop"))
def refs(item):
    place, _, name = item.rpartition(":")
    engines = pins.get("engines") or places[place or "box"]
    return engines[name]["images"].values()
print("\n".join(dict.fromkeys(ref for item in sys.argv[2].split(",") for ref in refs(item))))' "$pins" "$engines")" \
    || { echo "refusing: no images for $engines in $pins"; exit 1; }

failed=0
while read -r ref; do
    ok=0
    # Registries can reset a connection mid-layer and docker pull does not retry, so each image gets five attempts
    for attempt in 1 2 3 4 5; do
        if docker pull "$ref"; then
            ok=1
            break
        fi
        echo "$(date -u +%FT%TZ) pull of $ref failed, attempt $attempt of 5"
        [ "$attempt" -lt 5 ] && sleep "$delay"
    done
    if [ "$ok" -eq 1 ] && docker image inspect --format '{{json .RepoDigests}}' "$ref" | grep -qF "${ref##*@}"; then
        echo "image $ref present"
    else
        echo "refusing: $ref did not pull at its digest"
        failed=1
    fi
done <<< "$refs"
exit "$failed"
