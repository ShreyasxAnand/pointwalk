#!/bin/sh
# Every nvcc build goes through here, so all flags live in one place. Usage: nvcc.sh <source.cu> -o <program>
# sm_75 (T4) + sm_89 (L40S); -fmad=false and -ffp-contract=off keep CPU and GPU results bit-identical.
CUDA=/opt/pytorch/cuda
NVCC=$(command -v nvcc || echo "$CUDA/bin/nvcc")
exec "$NVCC" -O2 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_89,code=sm_89 -fmad=false -Xcompiler -ffp-contract=off -L"$CUDA/lib" "$@"
