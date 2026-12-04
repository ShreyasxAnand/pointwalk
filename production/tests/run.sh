#!/bin/sh
# Build and run every CPU test in production/tests/; exits 1 if any fails.
# Usage, from anywhere: production/tests/run.sh
cd "$(dirname "$0")/.."
mkdir -p build/tests

found=0
status=0
for f in tests/*.cpp; do
  [ -e "$f" ] || continue
  found=1
  name=$(basename "$f" .cpp)
  echo "== $name"
  # -ffp-contract=off: no fused multiply-add, so results match the GPU bit for bit.
  if ! g++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off "$f" -o "build/tests/$name"; then
    echo "FAILED to build: $name"; status=1; continue
  fi
  "./build/tests/$name" || { echo "FAILED: $name"; status=1; }
done

[ "$found" = 1 ] || echo "No tests yet: add a .cpp file to production/tests/"
exit $status
