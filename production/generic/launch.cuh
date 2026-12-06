#ifndef POINTWALK_GENERIC_LAUNCH_CUH
#define POINTWALK_GENERIC_LAUNCH_CUH

#include <climits>           // INT_MAX
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "color.h"           // Color
#include "geometry.h"        // Transform, ObjectBox, CameraModel, HeightGrid, Packed
#include "kernels.cuh"       // the kernels these functions launch
#include "photo.h"           // Photo
#include "point.h"           // Point
#include "range_image.h"     // SensorModel, RangeFrame

// Host functions that run a kernel: allocate, copy in, launch, copy back, free.
// Only .cu files include this. Each returns false, with a message, on a bad size.

// Exit with a message if a CUDA call fails (CUDA errors are otherwise silent).
#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  fprintf(stderr, "CUDA error: %s (%s line %d)\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

// ===== 360 depth picture =====

const float panoEmpty = 1e30f;   // no dot here: larger than any real distance

// Nearest distance (metres) per box of a W x H 360 picture of pts, seen through worldToSensor.
// Row by row, panoEmpty where no dot landed. On false, depth is unchanged.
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

// ===== Range image -> vehicle frame =====

// One vehicle-frame dot per box, same order; empty boxes become (0, 0, 0).
// On false, boxPoints is unchanged.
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

// ===== One transform per dot =====

// One Transform per box, between any two frames; all inputs the same length. Empty boxes become (0, 0, 0).
// On false, outPoints is unchanged.
inline bool applyTransformsGPU(const std::vector<Point>& inPoints, const std::vector<float>& ranges,
                               const std::vector<Transform>& transforms,
                               std::vector<Point>& outPoints) {
  const size_t numBoxes = inPoints.size();
  if (numBoxes == 0) {
    fprintf(stderr, "applyTransformsGPU: no boxes\n");
    return false;
  }
  if (numBoxes > static_cast<size_t>(INT_MAX)) {
    fprintf(stderr, "applyTransformsGPU: %zu boxes, more than an int can count\n", numBoxes);
    return false;
  }
  if (ranges.size() != numBoxes) {
    fprintf(stderr, "applyTransformsGPU: ranges has %zu entries, inPoints has %zu\n", ranges.size(), numBoxes);
    return false;
  }
  if (transforms.size() != numBoxes) {
    fprintf(stderr, "applyTransformsGPU: transforms has %zu entries, inPoints has %zu\n",
            transforms.size(), numBoxes);
    return false;
  }

  Point* d_inPoints;
  float* d_ranges;
  Transform* d_transforms;
  Point* d_outPoints;
  CHECK(cudaMalloc(&d_inPoints, numBoxes * sizeof(Point)));
  CHECK(cudaMalloc(&d_ranges, numBoxes * sizeof(float)));
  CHECK(cudaMalloc(&d_transforms, numBoxes * sizeof(Transform)));
  CHECK(cudaMalloc(&d_outPoints, numBoxes * sizeof(Point)));
  CHECK(cudaMemcpy(d_inPoints, inPoints.data(), numBoxes * sizeof(Point), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_ranges, ranges.data(), numBoxes * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_transforms, transforms.data(), numBoxes * sizeof(Transform), cudaMemcpyHostToDevice));

  const int threads = 256;
  const int blocks = static_cast<int>((numBoxes + threads - 1) / threads);   // round up to cover every box
  applyTransformsKernel<<<blocks, threads>>>(d_inPoints, d_ranges, d_transforms,
                                             static_cast<int>(numBoxes), d_outPoints);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());

  outPoints.resize(numBoxes);
  CHECK(cudaMemcpy(outPoints.data(), d_outPoints, numBoxes * sizeof(Point), cudaMemcpyDeviceToHost));
  cudaFree(d_inPoints);
  cudaFree(d_ranges);
  cudaFree(d_transforms);
  cudaFree(d_outPoints);
  return true;
}

// ===== Moving objects =====

// Set ranges to rangeMinReturn for dots inside a grown object box (vehicle frame, margin in metres).
// Sizes are checked even with zero boxes, which then launch nothing. On false, ranges is unchanged.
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

// Per dot (vehicle frame): the object number that owns it, or -1, and the dot in that object's box frame.
// Zero boxes launch nothing: every owner is -1. On false, owners and boxPoints are unchanged.
inline bool objectBoxOfDotsGPU(const std::vector<Point>& vehiclePoints, const std::vector<float>& ranges,
                               const std::vector<ObjectBox>& objectBoxes, float margin,
                               std::vector<int>& owners, std::vector<Point>& boxPoints) {
  const size_t numBoxes = vehiclePoints.size();
  if (numBoxes == 0) {
    fprintf(stderr, "objectBoxOfDotsGPU: no dots\n");
    return false;
  }
  if (numBoxes > static_cast<size_t>(INT_MAX) || objectBoxes.size() > static_cast<size_t>(INT_MAX)) {
    fprintf(stderr, "objectBoxOfDotsGPU: %zu dots, %zu object boxes, more than an int can count\n",
            numBoxes, objectBoxes.size());
    return false;
  }
  if (ranges.size() != numBoxes) {
    fprintf(stderr, "objectBoxOfDotsGPU: ranges has %zu entries, vehiclePoints has %zu\n", ranges.size(), numBoxes);
    return false;
  }
  if (objectBoxes.empty()) {
    owners.assign(numBoxes, -1);
    boxPoints.assign(numBoxes, Point{0.0f, 0.0f, 0.0f});
    return true;
  }
  const size_t numObjectBoxes = objectBoxes.size();

  Point* d_vehiclePoints;
  float* d_ranges;
  ObjectBox* d_objectBoxes;
  int* d_owners;
  Point* d_boxPoints;
  CHECK(cudaMalloc(&d_vehiclePoints, numBoxes * sizeof(Point)));
  CHECK(cudaMalloc(&d_ranges, numBoxes * sizeof(float)));
  CHECK(cudaMalloc(&d_objectBoxes, numObjectBoxes * sizeof(ObjectBox)));
  CHECK(cudaMalloc(&d_owners, numBoxes * sizeof(int)));
  CHECK(cudaMalloc(&d_boxPoints, numBoxes * sizeof(Point)));
  CHECK(cudaMemcpy(d_vehiclePoints, vehiclePoints.data(), numBoxes * sizeof(Point), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_ranges, ranges.data(), numBoxes * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_objectBoxes, objectBoxes.data(), numObjectBoxes * sizeof(ObjectBox), cudaMemcpyHostToDevice));
  // Bytes of 0x7f: a kernel that skips a dot leaves a value no test accepts.
  CHECK(cudaMemset(d_owners, 0x7f, numBoxes * sizeof(int)));
  CHECK(cudaMemset(d_boxPoints, 0x7f, numBoxes * sizeof(Point)));

  const int threads = 256;
  const int blocks = static_cast<int>((numBoxes + threads - 1) / threads);   // round up to cover every dot
  objectBoxOfDotsKernel<<<blocks, threads>>>(d_vehiclePoints, d_ranges, static_cast<int>(numBoxes),
                                             d_objectBoxes, static_cast<int>(numObjectBoxes), margin,
                                             d_owners, d_boxPoints);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());

  owners.resize(numBoxes);
  boxPoints.resize(numBoxes);
  CHECK(cudaMemcpy(owners.data(), d_owners, numBoxes * sizeof(int), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(boxPoints.data(), d_boxPoints, numBoxes * sizeof(Point), cudaMemcpyDeviceToHost));
  cudaFree(d_vehiclePoints);
  cudaFree(d_ranges);
  cudaFree(d_objectBoxes);
  cudaFree(d_owners);
  cudaFree(d_boxPoints);
  return true;
}

// ===== Camera photos =====

// Colour each dot a camera sees from its photo, one launch per camera in order (later wins).
// Sizes are checked even with zero cameras, which then launch nothing. On false, colors is unchanged.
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

// ===== Height grid =====

const float heightGridEmpty = 1e30f;   // no dot in this cell: larger than any real height

// The lowest dot of each cell of grid: packed (floorY - y in metres, dot number), row by row,
// packDepthIndex(heightGridEmpty, 0) where no dot landed. On false, cells is unchanged.
inline bool fillHeightGridGPU(const std::vector<Point>& pts, const HeightGrid& grid,
                              std::vector<Packed>& cells) {
  if (grid.nx <= 0 || grid.nz <= 0 || !(grid.cellSize > 0.0f) ||
      static_cast<long long>(grid.nx) * grid.nz > INT_MAX) {
    fprintf(stderr, "fillHeightGridGPU: grid is %d x %d cells of %g m, need at least 1 x 1, "
            "at most %d cells, and a cell size above 0\n", grid.nx, grid.nz, grid.cellSize, INT_MAX);
    return false;
  }
  if (pts.empty() || pts.size() > static_cast<size_t>(INT_MAX)) {
    fprintf(stderr, "fillHeightGridGPU: %zu dots, must be 1 to %d\n", pts.size(), INT_MAX);
    return false;
  }
  const int N = static_cast<int>(pts.size());
  const size_t numCells = static_cast<size_t>(grid.nx) * grid.nz;

  Point* d_pts;
  Packed* d_cells;
  CHECK(cudaMalloc(&d_pts, N * sizeof(Point)));
  CHECK(cudaMalloc(&d_cells, numCells * sizeof(Packed)));
  CHECK(cudaMemcpy(d_pts, pts.data(), N * sizeof(Point), cudaMemcpyHostToDevice));
  const std::vector<Packed> empty(numCells, packDepthIndex(heightGridEmpty, 0));
  CHECK(cudaMemcpy(d_cells, empty.data(), numCells * sizeof(Packed), cudaMemcpyHostToDevice));

  const int threads = 256;
  const int blocks = (N + threads - 1) / threads;   // round up to cover every dot
  fillHeightGridKernel<<<blocks, threads>>>(d_pts, N, grid, d_cells);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());

  cells.resize(numCells);
  CHECK(cudaMemcpy(cells.data(), d_cells, numCells * sizeof(Packed), cudaMemcpyDeviceToHost));
  cudaFree(d_pts);
  cudaFree(d_cells);
  return true;
}

#endif
