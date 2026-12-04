#ifndef POINTWALK_GENERIC_KERNELS_CUH
#define POINTWALK_GENERIC_KERNELS_CUH

#include "geometry.h"   // Transform, CameraModel, Packed and the math
#include "point.h"      // Point
#include "color.h"      // Color

// Every CUDA kernel, each with its own comment. Only .cu files include this.

// ===== Draw the dots from a camera (two passes) =====

// Pass 1, one thread per dot: keep the smallest packed (depth, dot) per pixel, so the nearest wins.
// cam.toCamera is world -> camera. Fill notes (width * height) with packDepthIndex(1e30f, 0) first.
__global__ void colorKernel(const Point* pts, int N, CameraModel cam, Packed* notes) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;

  Point p = pts[i];
  float xc, yc, zc;
  applyTransform(p.x, p.y, p.z, cam.toCamera, xc, yc, zc);
  float u, v;
  if (!cameraToPixel(xc, yc, zc, cam, u, v)) return;         // behind, or nearer than cameraMinDepth

  int px = (int)floorf(u);
  int py = (int)floorf(v);
  if (px < 0 || px >= cam.width || py < 0 || py >= cam.height) return;

  int idx = py * cam.width + px;
  Packed glued = packDepthIndex(zc, i);
  if (glued >= notes[idx]) return; // early out: not nearer than the stored note
  atomicMin(&notes[idx], glued);
}

// Pass 2, one thread per pixel: paint it the winning dot's colour, black if no dot landed.
__global__ void resolveKernel(const Packed* notes, const Color* colors, int numBoxes, Color* image) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= numBoxes) return;

  Packed note = notes[k];
  if (unpackDepth(note) >= 1e29f) {                 // still 1e30: empty
    image[k] = Color{0, 0, 0};
    return;
  }

  unsigned int dot = unpackIndex(note);
  image[k] = colors[dot];
}

// ===== 360 depth picture =====

// Keep the smaller of *address and val. Works because a positive float's
// bits sort the same way as the int with the same bits.
__device__ void atomicMinFloat(float*address, float val) {
    atomicMin((int*)address, __float_as_int(val));
}

// Nearest distance (metres) per box of a W x H 360 picture, world dots seen from worldToSensor.
// Fill depth (W * H, row by row) with 1e30 first. Dots nearer than panoMinDistance are skipped.
__global__ void panoDepthKernel(const Point* pts, int N, Transform worldToSensor,
                                int W, int H, float* depth) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N) return;
  Point pt = pts[idx];
  float x, y, z;
  float u, v, distance;
  applyTransform(pt.x, pt.y, pt.z, worldToSensor, x, y, z);
  sensorToPano(x, y, z, W, H, u, v, distance);
  if (distance < panoMinDistance) return;   // no direction: skip
  int col = static_cast<int>(u);
  int row = static_cast<int>(v);
  if (col == W) col = 0;
  if (row == H) row = H - 1;
  int index = row * W + col;
  atomicMinFloat(&depth[index], distance);
}

// ===== Range image -> vehicle frame =====

// Range image (H x W, a tilt per row, a turn per column) -> one vehicle-frame dot per box,
// same order. Empty boxes become (0, 0, 0).
__global__ void rangeToVehicleKernel(const float* ranges, int H, int W,
                                     const float* tiltOfRow, const float* turnOfColumn,
                                     Transform mount, Point* points) {
  const int box = blockIdx.x * blockDim.x + threadIdx.x;
  if (box >= H * W) return;                                // extra thread
  const float range = ranges[box];
  if (range <= rangeMinReturn) {
    points[box] = Point{0.0f, 0.0f, 0.0f};
    return;
  }
  const int row = box / W;
  const int col = box % W;
  const float tilt = tiltOfRow[row];
  const float turn = turnOfColumn[col];
  float xs, ys, zs;
  sphericalToSensor(tilt, turn, range, xs, ys, zs);
  float xv, yv, zv;
  applyTransform(xs, ys, zs, mount, xv, yv, zv);
  points[box] = Point{xv, yv, zv};
}

// ===== Vehicle frame -> world frame =====

// One vehicle -> world transform per box. Each t must already be small (origin near the drive):
// at ~15,000 m a float only steps in ~1 mm. Empty boxes become (0, 0, 0).
__global__ void vehicleToWorldKernel(const Point* vehiclePoints, const float* ranges,
                                     const Transform* vehicleToWorld, int numBoxes,
                                     Point* worldPoints) {
  const int box = blockIdx.x * blockDim.x + threadIdx.x;
  if (box >= numBoxes) return;
  const float range = ranges[box];
  if (range <= rangeMinReturn) {
    worldPoints[box] = Point{0.0f, 0.0f, 0.0f};
    return;
  }
  const Point vehiclePoint = vehiclePoints[box];
  const Transform& transform = vehicleToWorld[box];
  float xw, yw, zw;
  applyTransform(vehiclePoint.x, vehiclePoint.y, vehiclePoint.z, transform, xw, yw, zw);
  worldPoints[box] = Point{xw, yw, zw};
}

// ===== Moving objects =====

// Set ranges[box] to rangeMinReturn (no return) for a dot inside any object box grown by
// margin (metres). Pass only moving objects' boxes, vehicle frame. Other entries unchanged.
__global__ void dropInObjectBoxesKernel(const Point* vehiclePoints, float* ranges, int numBoxes,
                                        const ObjectBox* objectBoxes, int numObjectBoxes,
                                        float margin) {
  const int box = blockIdx.x * blockDim.x + threadIdx.x;
  if (box >= numBoxes) return;
  if (ranges[box] <= rangeMinReturn) return;
  const Point vehiclePoint = vehiclePoints[box];
  for (int i = 0; i < numObjectBoxes; ++i) {
    const ObjectBox& objectBox = objectBoxes[i];
    if (insideObjectBox(vehiclePoint.x, vehiclePoint.y, vehiclePoint.z, objectBox, margin)) {
      ranges[box] = rangeMinReturn;
      return;
    }
  }
}

// ===== Camera photos =====

// Give each dot with a return whose pixel is inside this photo that pixel's colour; others unchanged.
// camera.toCamera is vehicle -> camera. One launch per photo: later photos overwrite earlier ones.
__global__ void colorFromPhotoKernel(const Point* vehiclePoints, const float* ranges, int numBoxes,
                                     CameraModel camera, const Color* pixels, Color* colors) {
  const int box = blockIdx.x * blockDim.x + threadIdx.x;
  if (box >= numBoxes) return;
  if (ranges[box] <= rangeMinReturn) return;
  const Point vehiclePoint = vehiclePoints[box];
  float xc, yc, zc;
  applyTransform(vehiclePoint.x, vehiclePoint.y, vehiclePoint.z, camera.toCamera, xc, yc, zc);
  float u, v;
  if (!cameraToPixel(xc, yc, zc, camera, u, v)) return;
  if (u < 0 || u >= camera.width || v < 0 || v >= camera.height) return;
  const int col = static_cast<int>(u);
  const int row = static_cast<int>(v);
  colors[box] = pixels[row * camera.width + col];
}

#endif
