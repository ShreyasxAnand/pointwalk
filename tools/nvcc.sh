#!/bin/sh
# Every nvcc build in this repo goes through here, so the flags live in one place.
# Usage: tools/nvcc.sh <source.cu> -o <program>   (any other nvcc arguments pass through)
#   -fmad=false                    GPU: no fused multiply-add, so GPU and CPU match bit for bit
#   -Xcompiler -ffp-contract=off   CPU side of a .cu: same, for g++ (this g++ targets
#                                  x86-64-v3, which has FMA)
#   -L/opt/pytorch/cuda/lib        nvcc comes from the PyTorch env; its libraries
#                                  (libcudart_static.a, libcudadevrt.a) are in lib/, not lib64/
CUDA=/opt/pytorch/cuda
NVCC=$(command -v nvcc || echo "$CUDA/bin/nvcc")
exec "$NVCC" -O2 -arch=sm_75 -fmad=false -Xcompiler -ffp-contract=off -L"$CUDA/lib" "$@"
