#!/bin/sh
# Compile and run every GPU test in tests/ (needs the GPU). Flags: tools/nvcc.sh.
# Usage, from anywhere:  ./tests/run_gpu.sh
cd "$(dirname "$0")/.."
mkdir -p build

status=0
for f in tests/*.cu; do
  [ -e "$f" ] || continue
  name=$(basename "$f" .cu)
  echo "== $name"
  if ! tools/nvcc.sh "$f" -o "build/$name"; then echo "FAILED to build: $name"; status=1; continue; fi
  "./build/$name" || { echo "FAILED: $name"; status=1; }
done
exit $status
