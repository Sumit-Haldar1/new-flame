#!/usr/bin/env bash
set -euo pipefail

# Base example directory
BASE="/mydata/flame/lib/python/examples/coord_3_hier_syncfl_mnist_copy"

# IMPORTANT: run this script *inside* the 'flame' conda env:
# (flame) $ ./run_flame.sh

# Store all child PIDs here
pids=()

start_role() {
    local name="$1"   # just a label, used for logfile name
    local dir="$2"
    shift 2
    echo "Starting $name ..."
    (
        cd "$dir"
        # If you really need conda activate inside, uncomment next line:
        # source ~/miniconda3/etc/profile.d/conda.sh && conda activate flame
        python "$@" >"${name}.log" 2>&1
    ) &
    pids+=($!)
}

cleanup() {
    echo
    echo "Ctrl-C detected, stopping all roles..."
    for pid in "${pids[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            echo "  killing PID $pid"
            kill "$pid" 2>/dev/null || true
        fi
    done

    # Wait for all children to exit
    wait || true
    echo "All roles stopped. Bye."
}

trap cleanup INT TERM

########################################
# Start all roles in the background
########################################

# 1 coordinator
start_role "coord"          "$BASE/coordinator"       main.py config.json

# 1 top aggregator
start_role "topagg"         "$BASE/top_aggregator"    main.py configs/config_shm.json

# 2 middle aggregators
start_role "midagg1"        "$BASE/middle_aggregator" main.py configs/config_shm_1.json
start_role "midagg2"        "$BASE/middle_aggregator" main.py configs/config_shm_2.json

# 4 leaf aggregators
start_role "leafagg1"       "$BASE/leaf_aggregator"   main.py configs/config_shm_1.json
start_role "leafagg2"       "$BASE/leaf_aggregator"   main.py configs/config_shm_2.json
start_role "leafagg3"       "$BASE/leaf_aggregator"   main.py configs/config_shm_3.json
start_role "leafagg4"       "$BASE/leaf_aggregator"   main.py configs/config_shm_4.json

# 8 trainers
start_role "trainer1"       "$BASE/trainer"           main.py config1.json
start_role "trainer2"       "$BASE/trainer"           main.py config2.json
start_role "trainer3"       "$BASE/trainer"           main.py config3.json
start_role "trainer4"       "$BASE/trainer"           main.py config4.json
start_role "trainer5"       "$BASE/trainer"           main.py config5.json
start_role "trainer6"       "$BASE/trainer"           main.py config6.json
start_role "trainer7"       "$BASE/trainer"           main.py config7.json
start_role "trainer8"       "$BASE/trainer"           main.py config8.json

echo
echo "All roles started in background."
echo "  - No output will appear here (check *.log files if needed)."
echo "Press CTRL-C in this terminal whenever you want to stop everything."

# Wait for all children to finish (or until you hit Ctrl-C)
wait
