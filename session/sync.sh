#!/usr/bin/env bash
# Copies the code committed since the box's tarball onto the live box and records it, for a fix and a relaunch
set -euo pipefail

usage="usage: session/sync.sh HOST:SESSION_DIR|SESSION_DIR BASE_COMMIT [SSH_PORT]"
target="${1:?$usage}"
base_commit="${2:?$usage}"
port="${3:-22}"
cd "$(git rev-parse --show-toplevel)"
dirty="$(git status --porcelain --untracked-files=all -- embedparity session)"
if [ -n "$dirty" ]; then
    echo "$dirty"
    echo "refusing: commit the fix first, only committed code goes to the box"
    exit 1
fi
setup_inputs="$(git diff --name-only "$base_commit" HEAD -- requirements-gpu.txt requirements-gpu.in pyproject.toml)"
deleted="$(git diff --name-only --diff-filter=D "$base_commit" HEAD -- embedparity session)"
if [ -n "$setup_inputs$deleted" ]; then
    echo "$setup_inputs$deleted"
    echo "refusing: these need a new tarball and setup, not a sync"
    exit 1
fi
commit="$(git rev-parse HEAD)"
mapfile -t files < <(git diff --name-only --diff-filter=AM "$base_commit" HEAD -- embedparity session)
if [ "${#files[@]}" -eq 0 ]; then
    echo "nothing in embedparity/ or session/ changed since $base_commit"
    exit 0
fi
checklist="$(sha256sum "${files[@]}")"
record="$(python3 -I -c 'import json, sys, time; print(json.dumps({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "commit": sys.argv[1], "files": dict(line.split("  ", 1)[::-1] for line in sys.argv[2].splitlines())}))' "$commit" "$checklist")"

if [[ "$target" == *:* ]]; then
    host="${target%%:*}"
    remote="${target#*:}"
    # The session folder belongs to root, who ran setup; riftuser may sudo without a password. Compared by content:
    # a fix of the same size within the same second as the unpacked file would otherwise be skipped
    rsync -R -a --checksum --rsync-path="sudo rsync" -e "ssh -p $port" "${files[@]}" "$host:$remote/"
    if printf '%s\n' "${files[@]}" | grep -qx session/setup.sh; then
        rsync -a --checksum --rsync-path="sudo rsync" -e "ssh -p $port" session/setup.sh "$host:$remote/../../setup.sh"
    fi
    printf '%s\n' "$checklist" | ssh -p "$port" "$host" "cd $remote && sha256sum -c -"
    printf '%s\n' "$record" | ssh -p "$port" "$host" \
        "sudo mkdir -p $remote/results/session && sudo tee -a $remote/results/session/code-updates.jsonl"
else
    rsync -R -a --checksum "${files[@]}" "$target/"
    if printf '%s\n' "${files[@]}" | grep -qx session/setup.sh; then
        cp session/setup.sh "$target/../../setup.sh"
    fi
    (cd "$target" && printf '%s\n' "$checklist" | sha256sum -c -)
    mkdir -p "$target/results/session"
    printf '%s\n' "$record" | tee -a "$target/results/session/code-updates.jsonl"
fi
echo "synced ${#files[@]} files at $commit"
