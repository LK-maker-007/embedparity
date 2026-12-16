#!/usr/bin/env bash
# Streams the run log, pulls results every 5 minutes, and terminates the instance once they verify or at the cap
set -euo pipefail

usage="usage: session/pull.sh root@IP:/path/to/embedparity|/local/path INSTANCE_UUID INSTANCE_NAME CAP [SSH_PORT]"
source_dir="${1:?$usage}"
instance="${2:?$usage}"
expected_name="${3:?$usage}"
cap="${4:?$usage}"
port="${5:-22}"
# Only a full UUID can never match another project's instance
if ! [[ "$instance" =~ ^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$ ]]; then
    echo "refusing: $instance is not a full instance UUID"
    exit 2
fi
dest="results/box-$(date +%F)-$expected_name"
mkdir -p "$dest/results" "$dest/logs"

touch "$dest/stream.log"
if [[ "$source_dir" == *:* ]]; then
    host="${source_dir%%:*}"
    remote="${source_dir#*:}"
    # Keepalives end a dead connection instead of hanging on it: one pull hung 2 h 13 min in session 3
    rsync_shell=(-e "ssh -p $port -o ServerAliveInterval=30 -o ServerAliveCountMax=4")
else
    rsync_shell=()
fi

# A dropped connection resumes from the next unseen line, so the stream neither repeats nor skips
stream() {
    while true; do
        start=$(($(wc -l < "$dest/stream.log") + 1))
        if [ -n "${host:-}" ]; then
            ssh -p "$port" -o ServerAliveInterval=30 "$host" "tail -n +$start -F $remote/logs/run.log" \
                >> "$dest/stream.log" 2>> "$dest/stream-errors.log" || true
        else
            tail -n +"$start" -F "$source_dir/logs/run.log" >> "$dest/stream.log" 2>> "$dest/stream-errors.log" || true
        fi
        sleep 5
    done
}
stream &
streamer=$!
trap 'pkill -P "$streamer"; kill "$streamer"' EXIT
echo "streaming $source_dir/logs/run.log into $dest/stream.log"

pull() {
    # --delete keeps this per-box copy equal to the box: files the box moved aside no longer linger here
    rsync -a --delete --timeout=600 "${rsync_shell[@]}" "$source_dir/results/" "$dest/results/"
    rsync -a --delete --timeout=600 "${rsync_shell[@]}" "$source_dir/logs/" "$dest/logs/"
}

terminate() {
    rift instance inspect "$instance" --json > "$dest/instance-before-terminate.json"
    python3 -I - "$dest/instance-before-terminate.json" "$expected_name" <<'EOF'
import json, sys

def names(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "instance_name":
                yield value
            yield from names(value)
    elif isinstance(node, list):
        for item in node:
            yield from names(item)

found = list(names(json.load(open(sys.argv[1], encoding="utf-8"))))
print(f"instance_name in the inspect output: {found}")
raise SystemExit(0 if found == [sys.argv[2]] else f"refusing to terminate: expected exactly [{sys.argv[2]!r}]")
EOF
    echo "$(date -u +%FT%TZ) terminating $instance ($expected_name)"
    rift instance terminate "$instance" --yes --wait
    rift instance list --json > "$dest/instances-after-terminate.json"
    echo "instance list saved to $dest/instances-after-terminate.json"
}

while true; do
    pull || echo "WARNING: pull failed, retrying in 5 minutes"
    beat="$dest/logs/heartbeat.log"
    dollars=0
    if [ -f "$beat" ]; then
        last="$(awk 'END {print}' "$beat")"
        age=$(($(date +%s) - $(stat -c %Y "$beat")))
        dollars="$(echo "$last" | grep -o 'dollars=[0-9.]*' | cut -d= -f2)"
        echo "$(date -u +%FT%TZ) pulled; heartbeat ${age}s old: $last"
        if [ "$age" -gt 600 ]; then
            echo "WARNING: no heartbeat for $age s, the box may be hung"
        fi
        silent="$(echo "$last" | grep -o 'log_age_s=[0-9-]*' | cut -d= -f2)"
        if [ "${silent:-0}" -gt 600 ]; then
            echo "WARNING: the running step has printed nothing for $silent s"
        fi
    else
        echo "$(date -u +%FT%TZ) pulled; no heartbeat yet"
    fi
    early="$dest/results/session/early-SHA256SUMS"
    if [ -f "$early" ] && [ ! -f "$dest/early-verified" ]; then
        if (cd "$dest/results" && sha256sum -c session/early-SHA256SUMS); then
            echo "early manifest verified: the pull and hash path works" | tee "$dest/early-verified"
        else
            echo "WARNING: the early manifest did not verify"
        fi
    fi
    interim="$dest/results/session/interim-SHA256SUMS"
    if [ -f "$interim" ] && [ "$(sha256sum < "$interim")" != "${interim_seen:-}" ]; then
        if (cd "$dest/results" && sha256sum -c session/interim-SHA256SUMS); then
            echo "interim manifest verified after a failure: the box holds for a fix, not terminating"
        else
            echo "WARNING: the interim manifest did not verify"
        fi
        interim_seen="$(sha256sum < "$interim")"
    fi
    if [ -f "$dest/results/SHA256SUMS" ] && (cd "$dest/results" && sha256sum -c SHA256SUMS); then
        echo "manifest verified in $dest"
        terminate
        exit 0
    fi
    if awk -v d="$dollars" -v c="$cap" 'BEGIN {exit !(d >= c - 0.10)}'; then
        echo "\$$dollars spent, the cap is \$$cap: last pull, then terminate"
        pull || echo "WARNING: the last pull failed"
        terminate
        exit 1
    fi
    sleep 300
done
