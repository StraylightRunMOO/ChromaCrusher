#!/bin/sh
set -eu
cmake -S "$(dirname "$0")" -B "${BUILD_DIR:-build}" -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build "${BUILD_DIR:-build}" --parallel
ctest --test-dir "${BUILD_DIR:-build}" --output-on-failure
