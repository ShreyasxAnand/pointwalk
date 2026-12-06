#ifndef POINTWALK_FILL_KERNELS_CUH
#define POINTWALK_FILL_KERNELS_CUH

// The hole-filling kernels. Only .cu files include this.
#include "generic/geometry.h"   // Packed, unpackDepth
#include "fill.h"               // pullPixel, pushPixel, fillEmptyDepth

// Level 0's depths from the notes: one thread per pixel; empty notes give 1e30.
__global__ void depthFromNotesKernel(const Packed* notes, int numPixels, float* depth) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= numPixels) return;
  depth[k] = unpackDepth(notes[k]);
}

// Pull one level down: one thread per parent pixel of the W x H level, using pullPixel.
__global__ void pullKernel(const Color* childColor, const float* childDepth, int childW, int childH,
                           Color* color, float* depth, int W, int H) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;   // which parent pixel is mine?
  if (k >= W * H) return;
  pullPixel(childColor, childDepth, childW, childH, k / W, k % W, color[k], depth[k]);
}

// Push one level up: one thread per pixel of the W x H level, using pushPixel.
__global__ void pushKernel(const Color* parentColor, const float* parentDepth, int parentW, int parentH,
                           Color* color, float* depth, int W, int H) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;   // which pixel of this level is mine?
  if (k >= W * H) return;
  pushPixel(parentColor, parentDepth, parentW, parentH, k / W, k % W, color[k], depth[k]);
}

#endif
