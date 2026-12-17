#!/usr/bin/env bash
# Runs setup, then the session with no gap; on any failure it holds the box for a fix and a relaunch (DESIGN 16)
set -uo pipefail

# With LAUNCH_HUNT set, CASES names models and ENGINE a comma list, and session/hunt.py runs the hunter on them
usage="usage: session/launch.sh BASE TARBALL_SHA256 TARBALL STARTED RATE CAP [CASES] [ENGINE]"
base="${1:?$usage}"
sha="${2:?$usage}"
tarball="${3:?$usage}"
started="${4:?$usage}"
rate="${5:?$usage}"
cap="${6:?$usage}"
cases="${7:-}"
engine="${8:-}"
session="$base/embedparity/embedparity"
stamp() { date -u +%FT%TZ; }

echo "$(stamp) launch: base $base, started $started, rate $rate, cap $cap, cases ${cases:-all}, engine ${engine:-none}, setup timeout ${LAUNCH_SETUP_TIMEOUT:-7200} s"
mkdir -p "$base/embedparity"
rm -f "$base/FAILED"
if [ -n "${LAUNCH_SKIP_SETUP:-}" ]; then
    echo "$(stamp) setup skipped (LAUNCH_SKIP_SETUP), $base/embedparity/setup.log is the earlier setup's"
    setup_exit=0
else
    echo "$(stamp) setup starts, output in $base/embedparity/setup.log"
    SETUP_ENGINE="$engine" SETUP_PINS="${LAUNCH_HUNT:+hunt.json}" timeout "${LAUNCH_SETUP_TIMEOUT:-7200}" bash "$base/setup.sh" "$sha" "$tarball" "$base/embedparity" \
        > "$base/embedparity/setup.log" 2>&1
    setup_exit=$?
    echo "$(stamp) setup exit $setup_exit"
fi

run_exit=none
if [ "$setup_exit" -eq 0 ]; then
    cd "$session"
    mkdir -p logs
    cp "$base/embedparity/setup.log" logs/setup.log
    # Appended, so a relaunch keeps the earlier attempts' output in the one log pull.sh streams
    if [ -n "${LAUNCH_HUNT:-}" ]; then
        echo "$(stamp) hunt.py starts for $engine on $cases, output appended to $session/logs/run.log"
        env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 \
            .venv/bin/python -u session/hunt.py --started "$started" --rate "$rate" --cap "$cap" \
            --engines "$engine" --models "$cases" >> logs/run.log 2>&1
    elif [ -n "$engine" ]; then
        echo "$(stamp) serve.py starts for $engine, output appended to $session/logs/run.log"
        env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 \
            .venv/bin/python -u session/serve.py --started "$started" --rate "$rate" --cap "$cap" --engine "$engine" \
            ${cases:+--models "$cases"} ${GATE_E_MODEL:+--gate-e-model "$GATE_E_MODEL"} >> logs/run.log 2>&1
    else
        echo "$(stamp) run.py starts, output appended to $session/logs/run.log"
        env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 \
            .venv/bin/python -u session/run.py --started "$started" --rate "$rate" --cap "$cap" ${cases:+--cases "$cases"} \
            >> logs/run.log 2>&1
    fi
    run_exit=$?
    echo "$(stamp) session exit $run_exit"
fi

if [ "$setup_exit" -eq 0 ] && [ "$run_exit" -eq 0 ]; then
    echo "$(stamp) launch end: setup exit 0, run exit 0, done"
else
    echo "$(stamp) setup exit $setup_exit, run exit $run_exit" > "$base/FAILED"
    echo "$(stamp) launch end: setup exit $setup_exit, run exit $run_exit, HOLD"
fi
