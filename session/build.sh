#!/usr/bin/env bash
# Builds the session tarball from the committed code plus the inputs that live outside git.
set -euo pipefail

out_dir="${1:?usage: session/build.sh OUT_DIR}"
root="$(git rev-parse --show-toplevel)"
cd "$root"
dirty="$(git status --porcelain --untracked-files=all -- . ':!results')"
if [ -n "$dirty" ]; then
    echo "$dirty"
    echo "refusing: commit these first, the tarball must come from a clean commit"
    exit 1
fi
commit="$(git rev-parse HEAD)"
commit_time="$(git log -1 --format=%ct)"
mkdir -p "$out_dir"
stage="$out_dir/stage"
rm -rf "$stage"
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/embedparity"
git archive "$commit" | tar -x -C "$stage/embedparity"

mkdir -p "$stage/embedparity/results/pins" "$stage/embedparity/results/reference/labse" \
    "$stage/embedparity/results/gpu-gate" "$stage/embedparity/bin"
cp results/pins/images.json results/pins/phase3.json results/pins/hunt.json "$stage/embedparity/results/pins/"
# The cause search changes each config field to the values the Hub's configs hold; with no count on the box it would
# change none, so the newest count travels with the code (DESIGN-HUNT 14.18.1, 14.22)
fields="$(ls results/hunt/cover/fields-*.json | sort | awk 'END {print}')"
mkdir -p "$stage/embedparity/results/hunt/cover"
cp "$fields" "$stage/embedparity/results/hunt/cover/"
cp results/reference/labse/strings.json results/reference/labse/reproduce.json "$stage/embedparity/results/reference/labse/"
cp results/gpu-gate/e5-cpu.npz results/gpu-gate/qwen3-cpu.npz "$stage/embedparity/results/gpu-gate/"
# One Qwen3 TEI budget for every box: the one an RTX 4090 box chose at --memory 36g in session 2 (DESIGN 16.4), not
# the laptop's, which an 8g limit pushed down to 4,096
mkdir -p "$stage/embedparity/results/calibration"
cp results/box-2026-12-11/results/calibration/qwen3-budget.json "$stage/embedparity/results/calibration/"
cp "$(command -v uv)" "$stage/embedparity/bin/uv"

.venv/bin/python - "$stage/embedparity" "$commit" "$commit_time" <<'EOF'
import hashlib, json, sys
from pathlib import Path
import numpy as np

stage, commit, commit_time = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
full = Path("results/reference/labse/arrays.npz")
arrays = np.load(full)
np.savez(stage / "results/reference/labse/arrays.npz", erf=arrays["erf"], floor=arrays["floor"])
added = sorted(p for p in (stage / "results").rglob("*") if p.is_file()) + [stage / "bin/uv"]
record = {
    "commit": commit,
    "commit_time": commit_time,
    "reduced_from": {str(full): hashlib.sha256(full.read_bytes()).hexdigest()},
    "files": {str(p.relative_to(stage)): hashlib.sha256(p.read_bytes()).hexdigest() for p in added},
}
(stage / "provenance.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
print(f"provenance: commit {commit}, {len(record['files'])} added files")
EOF

tarball="$out_dir/embedparity-${commit:0:12}.tar.gz"
# Fixed order, owners, modes and times, and gzip without a timestamp, so one commit always gives one sha256
tar --sort=name --owner=0 --group=0 --numeric-owner --mode='u+rwX,go+rX,go-w' --mtime="@$commit_time" \
    -C "$stage" -cf - embedparity | gzip -n > "$tarball"
echo "tarball: $tarball, $(stat -c %s "$tarball") bytes"
sha256sum "$tarball"
