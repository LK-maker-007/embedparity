#!/usr/bin/env bash
# Sets up a fresh box from the session tarball, under nohup with its output in DEST/setup.log
set -euo pipefail

usage="usage: session/setup.sh TARBALL_SHA256 TARBALL DEST"
expected="${1:?$usage}"
tarball="${2:?$usage}"
dest="${3:?$usage}"
echo "== $(date -u +%FT%TZ) setup"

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

mkdir -p "$dest"
free_gb="$(df --output=avail -B1G "$dest" | awk 'NR == 2 {print $1}')"
# vLLM's and SGLang's images unpack to tens of GB on top of the reference stack
need=60
case "${SETUP_ENGINE:-}" in *vllm*|*sglang*) need=120 ;; esac
case "${SETUP_ENGINE:-}" in *vllm*sglang*|*sglang*vllm*) need=200 ;; esac
echo "free: $free_gb GB at $dest, need $need"
if [ "$free_gb" -lt "$need" ]; then
    echo "refusing: not enough free disk"
    exit 1
fi

actual="$(sha256sum "$tarball" | cut -d' ' -f1)"
echo "tarball sha256 $actual"
if [ "$actual" != "$expected" ]; then
    echo "refusing: expected $expected"
    exit 1
fi
# A rerun after a failure keeps the unpacked session, so fixes synced onto it since are not reverted
if [ -f "$dest/embedparity/provenance.json" ]; then
    echo "already unpacked in $dest/embedparity, kept as it is"
else
    tar -xzf "$tarball" -C "$dest"
fi
if ! cmp "$0" "$dest/embedparity/session/setup.sh"; then
    echo "refusing: this setup.sh differs from the one in the tarball"
    exit 1
fi
cd "$dest/embedparity"
python3 -I - <<'EOF'
import hashlib, json
from pathlib import Path

record = json.loads(Path("provenance.json").read_text(encoding="utf-8"))
bad = [p for p, digest in record["files"].items() if hashlib.sha256(Path(p).read_bytes()).hexdigest() != digest]
print(f"provenance: commit {record['commit']}, {len(record['files'])} files, {len(bad)} mismatched")
raise SystemExit(f"mismatched: {bad}" if bad else 0)
EOF

if ! docker info; then
    apt-get update
    apt-get install -y docker.io
fi
docker version

# The images download while the environment installs, each by its pinned digest (DESIGN 14.10, DESIGN-PHASE3 8)
if [ -n "${SETUP_ENGINE:-}" ]; then
    bash session/engine_images.sh "results/pins/${SETUP_PINS:-phase3.json}" "$SETUP_ENGINE" > pull-images.log 2>&1 &
else
    bash session/images.sh results/pins/images.json . 0.3.0 0.4.0 0.6.0 1.0.0 1.7.4 1.9.4 1.10.1 > pull-images.log 2>&1 &
fi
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
