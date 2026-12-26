#!/usr/bin/env bash
# Reduce every simulated night with upstream prose and prose2, then run both
# differential-photometry engines on both sets of raw fluxes (2 x 2).
#
# Usage: run_all.sh WORK_DIR UPSTREAM_SRC UPSTREAM_PYTHON PROSE2_PYTHON [DATA_SUBDIR]
#   WORK_DIR/DATA_SUBDIR (default "data") holds the nights from simulate.py;
#   results go to WORK_DIR/runs[_<DATA_SUBDIR>]/.
# Each engine gets its own HOME, so neither reads the user's ~/.prose.
set -euo pipefail

work=$(realpath "$1")
upstream_src=$(realpath "$2")
upstream_python=$3
prose2_python=$4
data_name=${5:-data}
here=$(dirname "$(realpath "$0")")
data="$work/$data_name"
runs="$work/runs${data_name#data}"
mkdir -p "$work/home-up" "$work/home-p2" "$runs/logs"

run_engine() {  # engine script args...
    local engine=$1
    shift
    if [[ $engine == up ]]; then
        HOME="$work/home-up" PYTHONPATH="$upstream_src" "$upstream_python" "$@"
    else
        HOME="$work/home-p2" "$prose2_python" "$@"
    fi
}

for night_dir in "$data"/*/; do
    night=$(basename "$night_dir")
    for extraction in up p2; do
        reduction="$runs/$extraction/$night"
        raw="$reduction/raw.npz"
        rm -f -- "$raw" "$reduction/status.json"
        if ! run_engine "$extraction" "$here/reduce.py" "$night_dir" "$reduction" \
            >"$runs/logs/reduce_${extraction}_$night.out" 2>"$runs/logs/reduce_${extraction}_$night.err"; then
            rm -f -- "$raw"
        fi
        for engine in up p2; do
            out="$runs/diff/${extraction}_$engine/$night"
            mkdir -p "$(dirname "$out")"
            rm -f -- "$out.npz" "$out.json"
            if [[ -f $raw ]]; then
                if ! run_engine "$engine" "$here/diffphot.py" "$raw" "$night_dir/truth.npz" "$out.npz" \
                    >/dev/null 2>"$runs/logs/diff_${extraction}_${engine}_$night.err"; then
                    rm -f -- "$out.npz"
                fi
            fi
        done
    done
    echo "done $night"
done
