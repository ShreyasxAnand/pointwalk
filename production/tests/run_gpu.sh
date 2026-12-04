#!/bin/sh
# Build (nvcc.sh) and run every GPU test in production/tests/; two read data/10023947602400723454_1120_000_1140_000.
# Usage, from anywhere: production/tests/run_gpu.sh
cd "$(dirname "$0")/.."
mkdir -p build/tests

status=0
for f in tests/*.cu; do
  [ -e "$f" ] || continue
  name=$(basename "$f" .cu)
  echo "== $name"
  if ! ./nvcc.sh "$f" -o "build/tests/$name"; then echo "FAILED to build: $name"; status=1; continue; fi
  "./build/tests/$name" || { echo "FAILED: $name"; status=1; }
done
exit $status
