#!/usr/bin/env bash
# Runs setup, then the session with no gap; on any failure it holds the box for a fix and a relaunch (DESIGN 16)
set -uo pipefail

# With LAUNCH_HUNT set, CASES is BOXES:BOX, ENGINE the box's PLACE:ENGINE images, and session/hunt.py runs that box's
# share of session/plan.json (DESIGN-HUNT 14.22); LAUNCH_ROOTS and LAUNCH_ROOTS_SHA name the laptop's roots archive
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
    roots_ok=1
    if [ -n "${LAUNCH_ROOTS:-}" ]; then
        # A relaunch keeps the unpacked roots, so what the box added to them is not overwritten
        if [ -f results/roots/laptop/results/hunt/ledger.jsonl ]; then
            echo "$(stamp) roots already unpacked, kept as they are"
        elif [ "$(sha256sum "$LAUNCH_ROOTS" | cut -d' ' -f1)" = "${LAUNCH_ROOTS_SHA:-}" ]; then
            tar -xzf "$LAUNCH_ROOTS" -C "$session" && echo "$(stamp) roots unpacked from $LAUNCH_ROOTS" || roots_ok=0
        else
            echo "$(stamp) refusing: $LAUNCH_ROOTS does not have sha256 ${LAUNCH_ROOTS_SHA:-}"
            roots_ok=0
        fi
    fi
    # Appended, so a relaunch keeps the earlier attempts' output in the one log pull.sh streams
    if [ "$roots_ok" -eq 0 ]; then
        echo "$(stamp) roots archive not unpacked: the box holds"
        run_exit=roots
    elif [ -n "${LAUNCH_HUNT:-}" ]; then
        echo "$(stamp) hunt.py starts for box ${cases##*:} of ${cases%%:*}, output appended to $session/logs/run.log"
        env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 \
            .venv/bin/python -u session/hunt.py --started "$started" --rate "$rate" --cap "$cap" \
            --plan session/plan.json --boxes "${cases%%:*}" --box "${cases##*:}" >> logs/run.log 2>&1
        run_exit=$?
    elif [ -n "$engine" ]; then
        echo "$(stamp) serve.py starts for $engine, output appended to $session/logs/run.log"
        env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 \
            .venv/bin/python -u session/serve.py --started "$started" --rate "$rate" --cap "$cap" --engine "$engine" \
            ${cases:+--models "$cases"} ${GATE_E_MODEL:+--gate-e-model "$GATE_E_MODEL"} >> logs/run.log 2>&1
        run_exit=$?
    else
        echo "$(stamp) run.py starts, output appended to $session/logs/run.log"
        env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 \
            .venv/bin/python -u session/run.py --started "$started" --rate "$rate" --cap "$cap" ${cases:+--cases "$cases"} \
            >> logs/run.log 2>&1
        run_exit=$?
    fi
    echo "$(stamp) session exit $run_exit"
fi

if [ "$setup_exit" -eq 0 ] && [ "$run_exit" = 0 ]; then
    echo "$(stamp) launch end: setup exit 0, run exit 0, done"
else
    echo "$(stamp) setup exit $setup_exit, run exit $run_exit" > "$base/FAILED"
    echo "$(stamp) launch end: setup exit $setup_exit, run exit $run_exit, HOLD"
fi
