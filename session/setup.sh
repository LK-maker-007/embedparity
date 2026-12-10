#!/usr/bin/env bash
# Sets up a fresh box from the session tarball; --rehearsal skips the steps that change the system
set -euo pipefail

rehearsal=0
if [ "${1:-}" = "--rehearsal" ]; then
    rehearsal=1
    shift
fi
expected="${1:?usage: session/setup.sh [--rehearsal] TARBALL_SHA256 TARBALL DEST}"
tarball="${2:?usage: session/setup.sh [--rehearsal] TARBALL_SHA256 TARBALL DEST}"
dest="${3:?usage: session/setup.sh [--rehearsal] TARBALL_SHA256 TARBALL DEST}"
echo "== $(date -u +%FT%TZ) setup, rehearsal=$rehearsal"

if [ "$rehearsal" = 0 ]; then
    for unit in apt-daily.timer apt-daily-upgrade.timer unattended-upgrades.service; do
        systemctl stop "$unit" || echo "systemctl stop $unit exited $?"
        echo "$unit: $(systemctl is-active "$unit" || true)"
    done
    packages="$(dpkg-query -W -f='${Package}\n' | grep -E '^(nvidia|libnvidia|cuda)' || true)"
    if [ -n "$packages" ]; then
        # shellcheck disable=SC2086
        apt-mark hold $packages
    fi
    echo "held: $(apt-mark showhold | tr '\n' ' ')"
fi

mkdir -p "$dest"
min_free=60
if [ "$rehearsal" = 1 ]; then
    min_free=15
fi
free_gb="$(df --output=avail -B1G "$dest" | awk 'NR == 2 {print $1}')"
echo "free: $free_gb GB at $dest, need $min_free"
if [ "$free_gb" -lt "$min_free" ]; then
    echo "refusing: not enough free disk"
    exit 1
fi

actual="$(sha256sum "$tarball" | cut -d' ' -f1)"
echo "tarball sha256 $actual"
if [ "$actual" != "$expected" ]; then
    echo "refusing: expected $expected"
    exit 1
fi
tar -xzf "$tarball" -C "$dest"
cd "$dest/embedparity"
python3 -I - <<'EOF'
import hashlib, json
from pathlib import Path

record = json.loads(Path("provenance.json").read_text(encoding="utf-8"))
bad = [p for p, digest in record["files"].items() if hashlib.sha256(Path(p).read_bytes()).hexdigest() != digest]
print(f"provenance: commit {record['commit']}, {len(record['files'])} files, {len(bad)} mismatched")
raise SystemExit(f"mismatched: {bad}" if bad else 0)
EOF

if [ "$rehearsal" = 0 ]; then
    if ! docker info; then
        apt-get update
        apt-get install -y docker.io
    fi
    docker version
fi

# The images download while the environment installs; each is pulled by its pinned digest, then tagged
image="ghcr.io/huggingface/text-embeddings-inference"
(
    for tag in 0.3.0 0.4.0 0.6.0 1.0.0 1.7.4 1.9.4 1.10.1; do
        digest="$(python3 -I -c 'import json, sys; print(json.load(open("results/pins/images.json"))[sys.argv[1]])' "$tag")"
        docker pull "$image@$digest"
        docker tag "$(docker image inspect --format '{{.Id}}' "$image@$digest")" "$image:cpu-$tag"
        docker image inspect --format '{{json .RepoDigests}}' "$image:cpu-$tag" | grep -F "$digest"
        echo "image cpu-$tag at $digest"
    done
) > pull-images.log 2>&1 &
pulls=$!

uv=./bin/uv
"$uv" --version
"$uv" python install 3.11.15
"$uv" venv --python 3.11.15 .venv
"$uv" pip install --python .venv/bin/python --require-hashes --torch-backend cu130 -r requirements-gpu.txt

if wait "$pulls"; then
    cat pull-images.log
else
    cat pull-images.log
    echo "refusing: an image did not pull at its pin"
    exit 1
fi
echo "== $(date -u +%FT%TZ) setup done in $dest/embedparity"
