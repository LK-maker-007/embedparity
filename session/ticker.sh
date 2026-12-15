#!/usr/bin/env bash
# Runs on the box over ssh (bash -s < session/ticker.sh) and prints one status line a second to stdout; its only file is in /dev/shm, never a *.log
base=/home/riftuser/embedparity
gpu_file=/dev/shm/embedparity-ticker-gpu
rx() { awk 'NR > 2 && $1 != "lo:" {s += $2} END {printf "%d", s}' /proc/net/dev; }
last() { [ -f "$1" ] && awk -F'\r' 'END {print $NF}' "$1" | cut -c1-140; }
# One nvidia-smi in loop mode: a fresh call takes 1 to 2 s with persistence mode off
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 1 > "$gpu_file" 2>&1 &
trap 'kill $!' EXIT
prev=$(rx)
t0=$(date +%s%N)
while true; do
    sleep 1
    now=$(rx)
    t1=$(date +%s%N)
    echo "$(date -u +%T) | rx $(( (now - prev) * 1000000000 / (t1 - t0) / 1024 )) KB/s | load $(cut -d' ' -f1 /proc/loadavg) | gpu $(last $gpu_file) | setup: $(last $base/setup.log) | images: $(last "$(ls -t $base/embedparity/pull-images-*.log 2>/dev/null | awk 'NR == 1')") | run: $(last $base/embedparity/logs/run.log)"
    prev=$now
    t0=$t1
done
