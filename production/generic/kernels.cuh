#ifndef POINTWALK_GENERIC_KERNELS_CUH
#define POINTWALK_GENERIC_KERNELS_CUH

#include "geometry.h"   // panoMinDistance, sensorToPano, rangeMinReturn, Transform,
                        // sphericalToSensor, applyTransform
#include "point.h"      // Point
#include "color.h"      // Color

// Every CUDA kernel, each with its own comment. Only .cu files include this.

// ===== Step 4: 360 depth picture =====

// Keep the smaller of *address and val. Works for distances because a
// positive float's bits sort the same way as the int with the same bits.
__device__ void atomicMinFloat(float*address, float val) {
    atomicMin((int*)address, __float_as_int(val));
}

// Dots -> a 360 depth picture: each box keeps its nearest dot's distance.
// In:  N dots, the world -> sensor transform, the picture's W and H.
// Out: depth, W * H distances, row by row; the caller fills it with 1e30
//      ("nothing here") first. Dots nearer than panoMinDistance are skipped.
// One thread per dot; many dots can land in one box: atomicMinFloat.
__global__ void panoDepthKernel(const Point* pts, int N, Transform worldToSensor,
                                int W, int H, float* depth) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N) return;
  Point pt = pts[idx];
  float x, y, z;
  float u, v, distance;
  applyTransform(pt.x, pt.y, pt.z, worldToSensor, x, y, z);   // world -> sensor
  sensorToPano(x, y, z, W, H, u, v, distance);
  if (distance < panoMinDistance) return;   // too close to be real: skip
  int col = static_cast<int>(u);
  int row = static_cast<int>(v);
  if (col == W) col = 0;
  if (row == H) row = H - 1;
  int index = row * W + col;
  atomicMinFloat(&depth[index], distance);
}

// ===== Step 7: unprojection, range image -> vehicle frame =====

// Range image -> one dot per box, in the vehicle frame (unprojection).
// In:  the distance grid (H x W), a tilt per row, a turn per column, the mount.
// Out: one dot per box, same order. Empty boxes become (0, 0, 0).
// One thread per box, each writes only its own slot: no atomics.
__global__ void rangeToVehicleKernel(const float* ranges, int H, int W,
                                     const float* tiltOfRow, const float* turnOfColumn,
                                     Transform mount, Point* points) {
  const int box = blockIdx.x * blockDim.x + threadIdx.x;
  if (box >= H * W) return;                                // the launch rounds up: extra thread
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

// ===== Step 8: merge frames, vehicle frame -> world frame =====

// Vehicle-frame dots -> world-frame dots, one per box.
// In:  the dots from rangeToVehicleKernel, the ranges (which boxes are
//      empty), one vehicle -> world transform per box, all numBoxes long.
//      Floats: each t must already be small (world origin moved near the
//      drive, in doubles on the CPU); a shift of ~15,000 m only steps in
//      ~1 mm as a float.
// Out: one dot per box in the world frame, same order. Empty boxes become (0, 0, 0).
// One thread per box, each writes only its own slot: no atomics.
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

// ===== Step 9: static scene, drop dots inside moving objects' boxes =====

// Drop every dot that falls inside one of this frame's object boxes.
// In:  vehiclePoints, numBoxes dots from rangeToVehicleKernel (one per range-image box);
//      ranges, same order; objectBoxes, numObjectBoxes boxes of this frame,
//      vehicle frame (the caller passes only moving objects); margin (metres)
//      added to each half size (insideObjectBox).
// Out: ranges: a dot with a return that is inside a grown box gets
//      rangeMinReturn (no return). Every other entry is unchanged, including
//      entries that had no return. Lengths unchanged.
// One thread per dot, looping over the object boxes; each writes only its own slot: no atomics.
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

// ===== Step 10: colour each dot from the camera photos =====

// Colour the dots one photo sees.
// In:  vehiclePoints, ranges, numBoxes (one per range-image box); camera
//      (vehicleToCamera, fx, fy, cx, cy, width, height); pixels:
//      camera.width * camera.height colours, row by row (pixel (col, row) at
//      row * width + col).
// Out: colors: a dot with a return, in front of the camera (cameraToPixel),
//      whose pixel (floor u, floor v) is inside the photo gets that pixel's
//      colour. Every other entry is unchanged. One launch per photo: a later
//      launch overwrites an earlier one where photos overlap.
// One thread per dot; each writes only its own slot: no atomics.
__global__ void colorFromPhotoKernel(const Point* vehiclePoints, const float* ranges, int numBoxes,
                                     CameraModel camera, const Color* pixels, Color* colors) {
  const int box = blockIdx.x * blockDim.x + threadIdx.x;
  if (box >= numBoxes) return;
  if (ranges[box] <= rangeMinReturn) return;
  const Point vehiclePoint = vehiclePoints[box];
  float xc, yc, zc;
  applyTransform(vehiclePoint.x, vehiclePoint.y, vehiclePoint.z, camera.vehicleToCamera, xc, yc, zc);
  float u, v;
  if (!cameraToPixel(xc, yc, zc, camera, u, v)) return;
  if (u < 0 || u >= camera.width || v < 0 || v >= camera.height) return;
  const int col = static_cast<int>(u);
  const int row = static_cast<int>(v);
  colors[box] = pixels[row * camera.width + col];
}

#endif
