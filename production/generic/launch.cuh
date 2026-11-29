#ifndef POINTWALK_GENERIC_LAUNCH_CUH
#define POINTWALK_GENERIC_LAUNCH_CUH

#include <climits>           // INT_MAX
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "color.h"           // Color
#include "geometry.h"        // Transform, ObjectBox, CameraModel
#include "kernels.cuh"       // rangeToVehicleKernel, vehicleToWorldKernel, dropInObjectBoxesKernel,
                             // colorFromPhotoKernel
#include "photo.h"           // Photo
#include "point.h"           // Point
#include "range_image.h"     // SensorModel, RangeFrame

// Host functions that run a kernel: allocate, copy in, launch, copy back, free.
// Only .cu files include this.

// Exit with a message if a CUDA call fails (CUDA errors are otherwise silent).
#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  fprintf(stderr, "CUDA error: %s (%s line %d)\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

// ===== Step 4: 360 depth picture =====

// Dots -> a 360 depth picture, on the GPU: each box keeps its nearest dot.
// In:  pts (any frame), worldToSensor (that frame -> the sensor), the picture's W and H.
// Out: depth, W * H distances (metres), row by row; panoEmpty where no dot landed.
//      false, with a message, if a size is wrong; depth is then not changed.
const float panoEmpty = 1e30f;   // "nothing here": larger than any real distance

inline bool panoDepthGPU(const std::vector<Point>& pts, const Transform& worldToSensor,
                         int W, int H, std::vector<float>& depth) {
  if (W <= 0 || H <= 0) {
    fprintf(stderr, "panoDepthGPU: picture is %d x %d, both must be at least 1\n", W, H);
    return false;
  }
  if (pts.empty() || pts.size() > static_cast<size_t>(INT_MAX)) {
    fprintf(stderr, "panoDepthGPU: %zu dots, must be 1 to %d\n", pts.size(), INT_MAX);
    return false;
  }
  const int N = static_cast<int>(pts.size());
  const size_t numBoxes = static_cast<size_t>(W) * H;

  Point* d_pts;
  float* d_depth;
  CHECK(cudaMalloc(&d_pts, N * sizeof(Point)));
  CHECK(cudaMalloc(&d_depth, numBoxes * sizeof(float)));
  CHECK(cudaMemcpy(d_pts, pts.data(), N * sizeof(Point), cudaMemcpyHostToDevice));
  const std::vector<float> empty(numBoxes, panoEmpty);
  CHECK(cudaMemcpy(d_depth, empty.data(), numBoxes * sizeof(float), cudaMemcpyHostToDevice));

  const int threads = 256;
  const int blocks = (N + threads - 1) / threads;   // round up to cover every dot
  panoDepthKernel<<<blocks, threads>>>(d_pts, N, worldToSensor, W, H, d_depth);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());

  depth.resize(numBoxes);
  CHECK(cudaMemcpy(depth.data(), d_depth, numBoxes * sizeof(float), cudaMemcpyDeviceToHost));
  cudaFree(d_pts);
  cudaFree(d_depth);
  return true;
}

// ===== Step 7: unprojection, range image -> vehicle frame =====

// Range image -> one dot per box, in the vehicle frame, on the GPU.
// In:  the sensor (H x W, tilts, turns, mount), one frame (H x W ranges and colours).
// Out: boxPoints, one Point per box, same order. Empty boxes become (0, 0, 0).
//      false, with a message, if a size is wrong; boxPoints is then not changed.
inline bool rangeToVehicleGPU(const SensorModel& sensor, const RangeFrame& frame,
                              std::vector<Point>& boxPoints) {
  const int H = sensor.H, W = sensor.W;
  if (H <= 0 || W <= 0) {
    fprintf(stderr, "rangeToVehicleGPU: sensor is %d x %d, both must be at least 1\n", H, W);
    return false;
  }
  if (frame.H != H || frame.W != W) {
    fprintf(stderr, "rangeToVehicleGPU: sensor is %d x %d but the frame is %d x %d\n",
            H, W, frame.H, frame.W);
    return false;
  }
  const size_t numBoxes = static_cast<size_t>(H) * W;
  if (sensor.tiltOfRow.size() != static_cast<size_t>(H)) {
    fprintf(stderr, "rangeToVehicleGPU: tiltOfRow has %zu entries, H is %d\n", sensor.tiltOfRow.size(), H);
    return false;
  }
  if (sensor.turnOfColumn.size() != static_cast<size_t>(W)) {
    fprintf(stderr, "rangeToVehicleGPU: turnOfColumn has %zu entries, W is %d\n", sensor.turnOfColumn.size(), W);
    return false;
  }
  if (frame.ranges.size() != numBoxes) {
    fprintf(stderr, "rangeToVehicleGPU: ranges has %zu entries, H x W is %zu\n", frame.ranges.size(), numBoxes);
    return false;
  }
  if (frame.colors.size() != numBoxes) {
    fprintf(stderr, "rangeToVehicleGPU: colors has %zu entries, H x W is %zu\n", frame.colors.size(), numBoxes);
    return false;
  }

  float* d_ranges;
  float* d_tiltOfRow;
  float* d_turnOfColumn;
  Point* d_points;
  CHECK(cudaMalloc(&d_ranges, numBoxes * sizeof(float)));
  CHECK(cudaMalloc(&d_tiltOfRow, H * sizeof(float)));
  CHECK(cudaMalloc(&d_turnOfColumn, W * sizeof(float)));
  CHECK(cudaMalloc(&d_points, numBoxes * sizeof(Point)));
  CHECK(cudaMemcpy(d_ranges, frame.ranges.data(), numBoxes * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_tiltOfRow, sensor.tiltOfRow.data(), H * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_turnOfColumn, sensor.turnOfColumn.data(), W * sizeof(float), cudaMemcpyHostToDevice));

  const int threads = 256;
  const int blocks = static_cast<int>((numBoxes + threads - 1) / threads);   // round up to cover every box
  rangeToVehicleKernel<<<blocks, threads>>>(d_ranges, H, W, d_tiltOfRow, d_turnOfColumn, sensor.mount, d_points);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());

  boxPoints.resize(numBoxes);
  CHECK(cudaMemcpy(boxPoints.data(), d_points, numBoxes * sizeof(Point), cudaMemcpyDeviceToHost));
  cudaFree(d_ranges);
  cudaFree(d_tiltOfRow);
  cudaFree(d_turnOfColumn);
  cudaFree(d_points);
  return true;
}

// ===== Step 8: merge frames, vehicle frame -> world frame =====

// Vehicle-frame dots -> world-frame dots, one per box, on the GPU.
// In:  vehiclePoints (from rangeToVehicleGPU), ranges (which boxes are empty),
//      one vehicle -> world Transform per box; all three the same length.
// Out: worldPoints, one Point per box, same order. Empty boxes become (0, 0, 0).
//      false, with a message, if a size is wrong; worldPoints is then not changed.
inline bool vehicleToWorldGPU(const std::vector<Point>& vehiclePoints, const std::vector<float>& ranges,
                              const std::vector<Transform>& vehicleToWorld,
                              std::vector<Point>& worldPoints) {
  const size_t numBoxes = vehiclePoints.size();
  if (numBoxes == 0) {
    fprintf(stderr, "vehicleToWorldGPU: no boxes\n");
    return false;
  }
  if (numBoxes > static_cast<size_t>(INT_MAX)) {
    fprintf(stderr, "vehicleToWorldGPU: %zu boxes, more than an int can count\n", numBoxes);
    return false;
  }
  if (ranges.size() != numBoxes) {
    fprintf(stderr, "vehicleToWorldGPU: ranges has %zu entries, vehiclePoints has %zu\n", ranges.size(), numBoxes);
    return false;
  }
  if (vehicleToWorld.size() != numBoxes) {
    fprintf(stderr, "vehicleToWorldGPU: vehicleToWorld has %zu entries, vehiclePoints has %zu\n",
            vehicleToWorld.size(), numBoxes);
    return false;
  }

  Point* d_vehiclePoints;
  float* d_ranges;
  Transform* d_vehicleToWorld;
  Point* d_worldPoints;
  CHECK(cudaMalloc(&d_vehiclePoints, numBoxes * sizeof(Point)));
  CHECK(cudaMalloc(&d_ranges, numBoxes * sizeof(float)));
  CHECK(cudaMalloc(&d_vehicleToWorld, numBoxes * sizeof(Transform)));
  CHECK(cudaMalloc(&d_worldPoints, numBoxes * sizeof(Point)));
  CHECK(cudaMemcpy(d_vehiclePoints, vehiclePoints.data(), numBoxes * sizeof(Point), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_ranges, ranges.data(), numBoxes * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_vehicleToWorld, vehicleToWorld.data(), numBoxes * sizeof(Transform), cudaMemcpyHostToDevice));

  const int threads = 256;
  const int blocks = static_cast<int>((numBoxes + threads - 1) / threads);   // round up to cover every box
  vehicleToWorldKernel<<<blocks, threads>>>(d_vehiclePoints, d_ranges, d_vehicleToWorld,
                                            static_cast<int>(numBoxes), d_worldPoints);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());

  worldPoints.resize(numBoxes);
  CHECK(cudaMemcpy(worldPoints.data(), d_worldPoints, numBoxes * sizeof(Point), cudaMemcpyDeviceToHost));
  cudaFree(d_vehiclePoints);
  cudaFree(d_ranges);
  cudaFree(d_vehicleToWorld);
  cudaFree(d_worldPoints);
  return true;
}

// ===== Step 9: static scene, drop dots inside moving objects' boxes =====

// Drop the dots that fall inside one frame's object boxes, on the GPU.
// In:  vehiclePoints (from rangeToVehicleGPU, one per range-image box);
//      objectBoxes, this frame's boxes (vehicle frame); margin (metres).
// In/Out: ranges, as long as vehiclePoints: a dot with a return inside a grown
//      box gets rangeMinReturn; every other entry is unchanged. Length unchanged.
// Zero object boxes: true, nothing is sent to the GPU, ranges unchanged.
// false, with a message, if a size is wrong (checked first, even with zero
// object boxes); ranges is then not changed.
inline bool dropInObjectBoxesGPU(const std::vector<Point>& vehiclePoints,
                                 const std::vector<ObjectBox>& objectBoxes, float margin,
                                 std::vector<float>& ranges) {
  const size_t numBoxes = vehiclePoints.size();
  if (numBoxes == 0) {
    fprintf(stderr, "dropInObjectBoxesGPU: no dots\n");
    return false;
  }
  if (numBoxes > static_cast<size_t>(INT_MAX) || objectBoxes.size() > static_cast<size_t>(INT_MAX)) {
    fprintf(stderr, "dropInObjectBoxesGPU: %zu dots, %zu object boxes, more than an int can count\n",
            numBoxes, objectBoxes.size());
    return false;
  }
  if (ranges.size() != numBoxes) {
    fprintf(stderr, "dropInObjectBoxesGPU: ranges has %zu entries, vehiclePoints has %zu\n", ranges.size(), numBoxes);
    return false;
  }
  if (objectBoxes.empty()) return true;   // nothing to drop: no launch
  const size_t numObjectBoxes = objectBoxes.size();

  Point* d_vehiclePoints;
  float* d_ranges;
  ObjectBox* d_objectBoxes;
  CHECK(cudaMalloc(&d_vehiclePoints, numBoxes * sizeof(Point)));
  CHECK(cudaMalloc(&d_ranges, numBoxes * sizeof(float)));
  CHECK(cudaMalloc(&d_objectBoxes, numObjectBoxes * sizeof(ObjectBox)));
  CHECK(cudaMemcpy(d_vehiclePoints, vehiclePoints.data(), numBoxes * sizeof(Point), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_ranges, ranges.data(), numBoxes * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_objectBoxes, objectBoxes.data(), numObjectBoxes * sizeof(ObjectBox), cudaMemcpyHostToDevice));

  const int threads = 256;
  const int blocks = static_cast<int>((numBoxes + threads - 1) / threads);   // round up to cover every dot
  dropInObjectBoxesKernel<<<blocks, threads>>>(d_vehiclePoints, d_ranges, static_cast<int>(numBoxes),
                                               d_objectBoxes, static_cast<int>(numObjectBoxes), margin);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());

  CHECK(cudaMemcpy(ranges.data(), d_ranges, numBoxes * sizeof(float), cudaMemcpyDeviceToHost));
  cudaFree(d_vehiclePoints);
  cudaFree(d_ranges);
  cudaFree(d_objectBoxes);
  return true;
}

// ===== Step 10: colour each dot from the camera photos =====

// Colour one frame's dots from its photos, on the GPU: one launch per camera,
// in the order given (a later camera wins where photos overlap).
// In:  vehiclePoints (from rangeToVehicleGPU), ranges (which boxes have a
//      return), all the same length; cameras and photos, one photo per camera,
//      photos[k] the size cameras[k] says.
// In/Out: colors, one per dot: a dot a camera sees gets that pixel's colour;
//      the others keep theirs.
// Zero cameras: true, nothing is sent to the GPU, colors unchanged.
// false, with a message, if a size is wrong (checked first, even with zero
// cameras); colors is then not changed.
inline bool colorFromPhotosGPU(const std::vector<Point>& vehiclePoints, const std::vector<float>& ranges,
                               const std::vector<CameraModel>& cameras, const std::vector<Photo>& photos,
                               std::vector<Color>& colors) {
  const size_t numBoxes = vehiclePoints.size();
  if (numBoxes == 0 || numBoxes > static_cast<size_t>(INT_MAX)) {
    fprintf(stderr, "colorFromPhotosGPU: %zu dots, must be 1 to %d\n", numBoxes, INT_MAX);
    return false;
  }
  if (ranges.size() != numBoxes || colors.size() != numBoxes) {
    fprintf(stderr, "colorFromPhotosGPU: %zu dots but %zu ranges and %zu colours\n",
            numBoxes, ranges.size(), colors.size());
    return false;
  }
  if (photos.size() != cameras.size()) {
    fprintf(stderr, "colorFromPhotosGPU: %zu cameras but %zu photos\n", cameras.size(), photos.size());
    return false;
  }
  for (size_t k = 0; k < cameras.size(); k++) {
    const CameraModel& c = cameras[k];
    const Photo& p = photos[k];
    if (c.width <= 0 || c.height <= 0 || p.width != c.width || p.height != c.height ||
        p.pixels.size() != static_cast<size_t>(c.width) * c.height) {
      fprintf(stderr, "colorFromPhotosGPU: camera %zu is %d x %d, its photo %d x %d with %zu pixels\n",
              k, c.width, c.height, p.width, p.height, p.pixels.size());
      return false;
    }
  }
  if (cameras.empty()) return true;   // nothing to colour with: no launch

  size_t largest = 0;   // pixels in the largest photo: one buffer serves every camera
  for (const Photo& p : photos) largest = p.pixels.size() > largest ? p.pixels.size() : largest;

  Point* d_vehiclePoints;
  float* d_ranges;
  Color* d_colors;
  Color* d_pixels;
  CHECK(cudaMalloc(&d_vehiclePoints, numBoxes * sizeof(Point)));
  CHECK(cudaMalloc(&d_ranges, numBoxes * sizeof(float)));
  CHECK(cudaMalloc(&d_colors, numBoxes * sizeof(Color)));
  CHECK(cudaMalloc(&d_pixels, largest * sizeof(Color)));
  CHECK(cudaMemcpy(d_vehiclePoints, vehiclePoints.data(), numBoxes * sizeof(Point), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_ranges, ranges.data(), numBoxes * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_colors, colors.data(), numBoxes * sizeof(Color), cudaMemcpyHostToDevice));

  const int threads = 256;
  const int blocks = static_cast<int>((numBoxes + threads - 1) / threads);   // round up to cover every dot
  for (size_t k = 0; k < cameras.size(); k++) {
    // cudaMemcpy waits for the previous launch, so the buffer is free to reuse.
    CHECK(cudaMemcpy(d_pixels, photos[k].pixels.data(), photos[k].pixels.size() * sizeof(Color),
                     cudaMemcpyHostToDevice));
    colorFromPhotoKernel<<<blocks, threads>>>(d_vehiclePoints, d_ranges, static_cast<int>(numBoxes),
                                              cameras[k], d_pixels, d_colors);
    CHECK(cudaGetLastError());
  }
  CHECK(cudaDeviceSynchronize());

  CHECK(cudaMemcpy(colors.data(), d_colors, numBoxes * sizeof(Color), cudaMemcpyDeviceToHost));
  cudaFree(d_vehiclePoints);
  cudaFree(d_ranges);
  cudaFree(d_colors);
  cudaFree(d_pixels);
  return true;
}

#endif
