// Every converted frame of a drive's top laser -> one point cloud in the world frame.
// Usage: merge_drive <converted folder> <output file> [held-back frame]
// The held-back frame, if given, is left out (for the step 8 check).
// Normally started by run.py --merge. Exits with 1 on any error, after printing it to stderr.
//
// World origin: frame 0's vehicle position (poses.bin always has every frame),
// so every dot is within the drive's own size of 0 and floats keep it to a few µm.

#include <cerrno>     // errno, ERANGE
#include <chrono>
#include <climits>    // INT_MIN, INT_MAX
#include <cstdio>
#include <cstdlib>    // strtol
#include <string>
#include <vector>
#include "generic/color.h"              // Color
#include "generic/point.h"              // Point
#include "generic/pointcloud.h"         // writePointCloud
#include "generic/geometry.h"           // rangeMinReturn, Transform
#include "generic/range_image.h"        // SensorModel, RangeFrame
#include "generic/launch.cuh"           // rangeToVehicleGPU, vehicleToWorldGPU, CHECK
#include "adapters/waymo_frame.h"       // loadWaymoSensor, loadWaymoFrame, loadWaymoPoses,
                                        // waymoPositionOf, waymoFrameExists
#include "adapters/waymo_adapter.h"     // waymoVehicleToWorld

const int laser = 1;   // the top laser: the only one with a beam table

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) {
    fprintf(stderr, "usage: %s <converted folder> <output file> [held-back frame]\n", argv[0]);
    return 1;
  }
  const std::string folder = argv[1];
  const std::string outPath = argv[2];
  int heldBack = -1;   // -1: no frame held back
  if (argc == 4) {
    errno = 0;
    char* end = nullptr;
    const long v = strtol(argv[3], &end, 10);
    if (end == argv[3] || *end != '\0' || errno == ERANGE || v < 0 || v > INT_MAX) {
      fprintf(stderr, "held-back frame must be a whole number, 0 or more, got \"%s\"\n", argv[3]);
      return 1;
    }
    heldBack = static_cast<int>(v);
  }

  cudaDeviceProp gpu;
  CHECK(cudaGetDeviceProperties(&gpu, 0));
  const auto start = std::chrono::steady_clock::now();

  // ---- 1. Once per drive: the sensor, the poses, the world origin ----
  SensorModel sensor;
  std::vector<WaymoPose> poses;
  if (!loadWaymoSensor(folder.c_str(), laser, sensor)) return 1;
  if (!loadWaymoPoses(folder.c_str(), poses)) return 1;
  const int numFrames = static_cast<int>(poses.size());
  if (heldBack >= numFrames) {
    fprintf(stderr, "held-back frame %d: the drive has frames 0 to %d\n", heldBack, numFrames - 1);
    return 1;
  }
  double origin[3];
  waymoPositionOf(poses[0], origin);

  // ---- 2. Every converted frame: range image -> vehicle -> world, keep returns ----
  std::vector<Point> pts;
  std::vector<Color> colors;
  int merged = 0, missing = 0;
  RangeFrame rangeFrame;
  std::vector<Point> vehiclePoints, worldPoints;
  std::vector<Transform> vehicleToWorldOfBox;
  for (int frame = 0; frame < numFrames; frame++) {
    if (frame == heldBack) continue;
    if (!waymoFrameExists(folder.c_str(), frame, laser)) {
      missing++;
      continue;
    }
    if (!loadWaymoFrame(folder.c_str(), frame, laser, rangeFrame)) return 1;
    if (!rangeToVehicleGPU(sensor, rangeFrame, vehiclePoints)) return 1;

    Transform vehicleToWorld;
    waymoVehicleToWorld(poses[frame], origin, vehicleToWorld);
    vehicleToWorldOfBox.assign(vehiclePoints.size(), vehicleToWorld);   // one pose per frame
    if (!vehicleToWorldGPU(vehiclePoints, rangeFrame.ranges, vehicleToWorldOfBox, worldPoints)) return 1;

    for (size_t box = 0; box < worldPoints.size(); box++) {
      if (!(rangeFrame.ranges[box] > rangeMinReturn)) continue;
      pts.push_back(worldPoints[box]);
      colors.push_back(rangeFrame.colors[box]);
    }
    merged++;
  }
  if (merged == 0) {
    fprintf(stderr, "%s: no frame to merge\n", folder.c_str());
    return 1;
  }
  if (pts.size() > static_cast<size_t>(INT_MAX)) {
    fprintf(stderr, "%zu dots: more than the point-cloud file can hold\n", pts.size());
    return 1;
  }
  const double mergeMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

  // ---- 3. Write (the writer prints its own errors) ----
  if (!writePointCloud(outPath.c_str(), pts, colors)) return 1;
  const double totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

  printf("GPU: %s\n", gpu.name);
  printf("frames merged: %d of %d", merged, numFrames);
  if (heldBack >= 0) printf(" (frame %d held back)", heldBack);
  if (missing > 0) printf(" (%d not converted)", missing);
  printf("\ntotal dots: %zu\n", pts.size());
  printf("time: %.0f ms to merge, %.0f ms with writing -> saved %s\n", mergeMs, totalMs, outPath.c_str());
  return 0;
}
