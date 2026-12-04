#!/bin/sh
# Compile and run every CPU test in history/tests/. No GPU needed.
# Runs them all, then exits 1 if any failed to build or failed a check.
# Usage, from anywhere:  history/tests/run.sh
cd "$(dirname "$0")/.."
mkdir -p build

found=0
status=0
for f in tests/*.cpp; do
  [ -e "$f" ] || continue
  found=1
  name=$(basename "$f" .cpp)
  echo "== $name"
  # -ffp-contract=off: do not fuse multiply-add, same reason as -fmad=false on the GPU.
  if ! g++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off -Isrc "$f" -o "build/$name"; then
    echo "FAILED to build: $name"; status=1; continue
  fi
  "./build/$name" || { echo "FAILED: $name"; status=1; }
done

[ "$found" = 1 ] || echo "No tests yet: add a .cpp file to tests/"
exit $status
