#!/usr/bin/env bash
# Holds the box and says so when it goes silent, unreachable, or its launcher ends without success; it terminates
# only when the clock reaches the cap (DESIGN 16.1)
set -uo pipefail

usage="usage: session/watchdog.sh HOST PORT INSTANCE_UUID INSTANCE_NAME STARTED_EPOCH RATE CAP"
host="${1:?$usage}"
port="${2:?$usage}"
instance="${3:?$usage}"
expected_name="${4:?$usage}"
started="${5:?$usage}"
rate="${6:?$usage}"
cap="${7:?$usage}"
interval="${WATCH_INTERVAL:-60}"
silence="${WATCH_SILENCE:-900}"
rx_min="${WATCH_RX_MIN:-1048576}"
unreachable="${WATCH_UNREACHABLE:-1200}"
after_end="${WATCH_AFTER_END:-3600}"
# A failed launch holds the box for a fix; with no relaunch within this long, the box is ended (DESIGN-HUNT 14.22)
hold_limit="${WATCH_HOLD_LIMIT:-1800}"
base="${WATCH_LOCAL_BASE:-/home/riftuser}"
if ! [[ "$instance" =~ ^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$ ]]; then
    echo "refusing: $instance is not a full instance UUID"
    exit 2
fi
dest="results/box-$(date +%F)-$expected_name"
mkdir -p "$dest"

# One line from the box: its clock, the newest log change (the heartbeat excluded, it ticks regardless), received bytes
probe="b=$base; echo now=\$(date +%s) \
newest=\$(find \$b/launch.log \$b/embedparity -maxdepth 3 -name '*.log' ! -name heartbeat.log -printf '%T@\n' | sort -n | awk 'END {printf \"%d\", \$1}') \
rx=\$(awk 'NR > 2 && \$1 != \"lo:\" {s += \$2} END {printf \"%d\", s}' /proc/net/dev) \
end=\$(grep -c 'launch end:' \$b/launch.log) held=\$(test -e \$b/FAILED && echo 1 || echo 0)"

terminate() {
    echo "$(date -u +%FT%TZ) KILL: $1"
    if [ -z "${WATCH_LOCAL_BASE:-}" ]; then
        timeout 300 rsync -a -e "ssh -p $port" "$host:$base/launch.log" "$host:$base/embedparity/setup.log" "$dest/" \
            || echo "WARNING: last log pull failed"
        timeout 1800 rsync -a -e "ssh -p $port" "$host:$base/embedparity/embedparity/logs/" "$dest/logs/" \
            || echo "WARNING: last logs/ pull failed"
        timeout 1800 rsync -a -e "ssh -p $port" "$host:$base/embedparity/embedparity/results/" "$dest/results/" \
            || echo "WARNING: last results/ pull failed"
    fi
    rift instance inspect "$instance" --json > "$dest/watchdog-before-terminate.json"
    python3 -I - "$dest/watchdog-before-terminate.json" "$expected_name" <<'EOF'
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
    if [ $? -ne 0 ]; then
        echo "$(date -u +%FT%TZ) name check failed, the box keeps running"
        exit 3
    fi
    echo "$(date -u +%FT%TZ) terminating $instance ($expected_name)"
    rift instance terminate "$instance" --yes --wait
    echo "terminate exit $?"
    rift instance list --json > "$dest/watchdog-instances-after-terminate.json"
    echo "instance list saved to $dest/watchdog-instances-after-terminate.json"
    exit 1
}

held=""
hold() {
    if [ "$held" != "$1" ]; then
        echo "$(date -u +%FT%TZ) HOLD: $1"
        held="$1"
    fi
}
clear_hold() {
    if [ -n "$held" ]; then
        echo "$(date -u +%FT%TZ) RESUMED after: $held"
        held=""
    fi
}

echo "$(date -u +%FT%TZ) watching $instance: holds on silence ${silence} s with under ${rx_min} bytes received, unreachable ${unreachable} s, a failed launch, or up ${after_end} s after a finished one; terminates at the cap \$$cap"
rx_times=()
rx_values=()
last_seen=$(date +%s)
while true; do
    now=$(date +%s)
    spent="$(awk -v n="$now" -v s="$started" -v r="$rate" 'BEGIN {printf "%.2f", (n - s) / 3600 * r}')"
    if awk -v d="$spent" -v c="$cap" 'BEGIN {exit !(d >= c - 0.10)}'; then
        terminate "\$$spent by the clock, the cap is \$$cap"
    fi
    gone="$(rift instance inspect "$instance" --json 2>&1 > /dev/null)"
    if [[ "$gone" == *"not found"* ]]; then
        echo "$(date -u +%FT%TZ) instance gone: $gone"
        exit 0
    fi
    if [ -n "${WATCH_LOCAL_BASE:-}" ]; then
        line="$(bash -c "$probe")"
    else
        line="$(timeout 60 ssh -p "$port" -o ConnectTimeout=20 -o BatchMode=yes "$host" "$probe")"
    fi
    if [[ "$line" =~ now=([0-9]+)\ newest=([0-9]+)\ rx=([0-9]+)\ end=([0-9]+)\ held=([01]) ]]; then
        last_seen=$now
        box_now=${BASH_REMATCH[1]}
        quiet=$((box_now - BASH_REMATCH[2]))
        rx_times+=("$box_now")
        rx_values+=("${BASH_REMATCH[3]}")
        while [ $((box_now - rx_times[0])) -gt "$silence" ]; do
            rx_times=("${rx_times[@]:1}")
            rx_values=("${rx_values[@]:1}")
        done
        received=$((BASH_REMATCH[3] - rx_values[0]))
        window=$((box_now - rx_times[0]))
        failed=${BASH_REMATCH[5]}
        [ "$failed" -eq 1 ] || unset failed_at
        echo "$(date -u +%FT%TZ) \$$spent; newest log ${quiet} s old; received ${received} bytes in the last ${window} s; launch end ${BASH_REMATCH[4]}; failed $failed"
        if [ "${BASH_REMATCH[4]}" -eq 0 ]; then
            unset ended_at
        fi
        if [ "$failed" -eq 1 ]; then
            failed_at=${failed_at:-$now}
            hold "the launch failed; fix, sync and relaunch"
            if [ $((now - failed_at)) -ge "$hold_limit" ]; then
                terminate "the launch failed $((now - failed_at)) s ago and no relaunch came"
            fi
        elif [ "${BASH_REMATCH[4]}" -gt 0 ]; then
            # A finished launch is quiet by design while pull.sh downloads, verifies and terminates
            ended_at=${ended_at:-$now}
            if [ $((now - ended_at)) -ge "$after_end" ]; then
                hold "the launch finished $((now - ended_at)) s ago and the box is still up"
            else
                clear_hold
            fi
        elif [ "$quiet" -ge "$silence" ] && [ "$window" -ge $((silence - 2 * interval)) ] && [ "$received" -lt "$rx_min" ]; then
            hold "no log change for ${quiet} s and ${received} bytes received in ${window} s"
        else
            clear_hold
        fi
    else
        echo "$(date -u +%FT%TZ) \$$spent; box unreachable for $((now - last_seen)) s: ${line:-no output}"
        if [ $((now - last_seen)) -ge "$unreachable" ]; then
            hold "box unreachable for $((now - last_seen)) s"
        fi
    fi
    sleep "$interval"
done
