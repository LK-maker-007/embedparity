#!/usr/bin/env bash
# Pulls the box's results and logs every 5 minutes until its manifest verifies
set -euo pipefail

source_dir="${1:?usage: session/pull.sh USER@HOST:/path/to/embedparity | /local/path/to/embedparity}"
dest="results/box-$(date +%F)"
mkdir -p "$dest"
while true; do
    rsync -a "$source_dir/results/" "$dest/results/"
    rsync -a "$source_dir/logs/" "$dest/logs/"
    beat="$dest/logs/heartbeat.log"
    if [ -f "$beat" ]; then
        last="$(awk 'END {print}' "$beat")"
        age=$(($(date +%s) - $(stat -c %Y "$beat")))
        dollars="$(echo "$last" | grep -o 'dollars=[0-9.]*' | cut -d= -f2)"
        echo "$(date -u +%FT%TZ) pulled; heartbeat ${age}s old: $last"
        if [ "$age" -gt 600 ]; then
            echo "WARNING: no heartbeat for $age s, the box may be hung"
        fi
        if awk -v d="$dollars" 'BEGIN {exit !(d >= 4.5)}'; then
            echo "WARNING: \$$dollars spent of the \$5.00 cap, terminate soon"
        fi
    else
        echo "$(date -u +%FT%TZ) pulled; no heartbeat yet"
    fi
    if [ -f "$dest/results/SHA256SUMS" ] && (cd "$dest/results" && sha256sum -c SHA256SUMS); then
        echo "manifest verified in $dest: terminate the instance now"
        exit 0
    fi
    sleep 300
done
