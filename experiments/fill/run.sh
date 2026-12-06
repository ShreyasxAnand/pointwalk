#!/bin/sh
# Build the fill experiment's tests and viewer (production headers via -I) and run the tests.
cd "$(dirname "$0")"
P=../../production
mkdir -p build
status=0
g++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off -I$P tests/test_pull_push.cpp -o build/test_pull_push && ./build/test_pull_push || status=1
$P/nvcc.sh -I$P tests/test_pull_push_kernel.cu -o build/test_pull_push_kernel && ./build/test_pull_push_kernel || status=1
$P/nvcc.sh -I$P viewer_fill.cu -o build/viewer_fill || status=1
exit $status
