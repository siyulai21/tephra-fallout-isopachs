#!/bin/sh
# For a later published signed packet, keep each edition separate from the 29.
set -eu
if [ "$#" -eq 0 ]; then
    echo "Usage: $0 SLUG [SLUG ...]" >&2
    exit 2
fi
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON="${PYTHON:-.venv/bin/python}"
for slug in "$@"; do
    "$PYTHON" -m benchmarks.wrapped_angular.idw_control --write --published "$slug"
    "$PYTHON" -m benchmarks.wrapped_angular.idw_control --verify --published "$slug"
    "$PYTHON" comparisons/wrapped-angular-covariance/idw-control/crosscheck.py --published "$slug"
done
