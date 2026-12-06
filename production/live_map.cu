// Replays a drive frame by frame, appending each frame's world dots to one map kept on the GPU.
// Usage: live_map <converted folder> [--color] [--no-compensation] [--compare <merge_drive file>]

#include <algorithm>   // sort
#include <chrono>
#include <cstdio>
#include <cstring>     // memcmp
#include <string>
#include <vector>
#include "generic/color.h"              // Color
#include "generic/point.h"              // Point
#include "generic/pointcloud.h"         // readPointCloud
#include "generic/geometry.h"           // Transform
#include "generic/range_image.h"        // SensorModel, RangeFrame
#include "generic/launch.cuh"           // rangeToVehicleGPU, applyTransformsGPU, colorFromPhotosGPU,
                                        // appendKeptGPU, CHECK
#include "generic/photo.h"              // Photo
#include "adapters/waymo_frame.h"       // loadWaymoSensor/Frame/Poses/Cameras/Photo/Compensation,
                                        // waymoPositionOf, waymoFrameExists
#include "adapters/waymo_adapter.h"     // waymoVehicleToWorld

const int laser = 1;   // the top laser: the only one with a beam table

static double median(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main(int argc, char** argv) {
  bool colorDots = false, compensate = true;
  const char* comparePath = nullptr;
  std::vector<const char*> args;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    if (a == "--color") colorDots = true;
    else if (a == "--no-compensation") compensate = false;
    else if (a == "--compare" && i + 1 < argc) comparePath = argv[++i];
    else args.push_back(argv[i]);
  }
  if (args.size() != 1) {
    fprintf(stderr, "usage: %s <converted folder> [--color] [--no-compensation] [--compare <merge_drive file>]\n",
            argv[0]);
    return 1;
  }
  const std::string folder = args[0];

  cudaDeviceProp gpu;
  CHECK(cudaGetDeviceProperties(&gpu, 0));

  // ---- Once per drive: sensor, poses, origin, cameras ----
  SensorModel sensor;
  std::vector<WaymoPose> poses;
  if (!loadWaymoSensor(folder.c_str(), laser, sensor)) return 1;
  if (!loadWaymoPoses(folder.c_str(), poses)) return 1;
  const int numFrames = static_cast<int>(poses.size());
  double origin[3];
  waymoPositionOf(poses[0], origin);
  std::vector<CameraModel> cameras;   // --color only, front camera last
  std::vector<int> cameraNames;
  if (colorDots && !loadWaymoCameras(folder.c_str(), cameras, cameraNames)) return 1;

  // ---- The map on the GPU: room for every box of every frame ----
  const int numBoxes = sensor.H * sensor.W;
  const long long capacity = static_cast<long long>(numFrames) * numBoxes;
  Point* d_mapPoints;
  Color* d_mapColors;
  Point* d_framePoints;   // one frame's world dots, one per box
  Color* d_frameColors;
  float* d_frameRanges;   // <= rangeMinReturn: no return, not appended
  CHECK(cudaMalloc(&d_mapPoints, capacity * sizeof(Point)));
  CHECK(cudaMalloc(&d_mapColors, capacity * sizeof(Color)));
  CHECK(cudaMalloc(&d_framePoints, numBoxes * sizeof(Point)));
  CHECK(cudaMalloc(&d_frameColors, numBoxes * sizeof(Color)));
  CHECK(cudaMalloc(&d_frameRanges, numBoxes * sizeof(float)));
  int mapCount = 0;

  cudaEvent_t appendStart, appendEnd;
  CHECK(cudaEventCreate(&appendStart));
  CHECK(cudaEventCreate(&appendEnd));

  // ---- Every frame: range image -> vehicle -> world, append the returns ----
  std::vector<Photo> photos;
  RangeFrame rangeFrame;
  std::vector<Point> vehiclePoints, worldPoints, compensatedPoints;
  std::vector<Transform> captureToFrame, vehicleToWorldOfBox;
  std::vector<double> frameMs, appendMs;
  int replayed = 0, missing = 0;
  for (int frame = 0; frame < numFrames; frame++) {
    if (!waymoFrameExists(folder.c_str(), frame, laser)) {
      missing++;
      continue;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!loadWaymoFrame(folder.c_str(), frame, laser, rangeFrame)) return 1;
    if (!rangeToVehicleGPU(sensor, rangeFrame, vehiclePoints)) return 1;
    if (colorDots) {   // colour the raw dots with the mount alone, before compensation
      photos.resize(cameras.size());
      for (size_t k = 0; k < cameras.size(); k++)
        if (!loadWaymoPhoto(folder.c_str(), frame, cameraNames[k], photos[k])) return 1;
      if (!colorFromPhotosGPU(vehiclePoints, rangeFrame.ranges, cameras, photos, rangeFrame.colors)) return 1;
    }
    if (compensate) {   // each dot: vehicle at capture time -> vehicle at frame instant
      if (!loadWaymoCompensation(folder.c_str(), frame, laser, poses[frame], sensor.H, sensor.W, captureToFrame)) return 1;
      if (!applyTransformsGPU(vehiclePoints, rangeFrame.ranges, captureToFrame, compensatedPoints)) return 1;
      vehiclePoints.swap(compensatedPoints);
    }
    Transform vehicleToWorld;
    waymoVehicleToWorld(poses[frame], origin, vehicleToWorld);
    vehicleToWorldOfBox.assign(vehiclePoints.size(), vehicleToWorld);
    if (!applyTransformsGPU(vehiclePoints, rangeFrame.ranges, vehicleToWorldOfBox, worldPoints)) return 1;

    CHECK(cudaMemcpy(d_framePoints, worldPoints.data(), numBoxes * sizeof(Point), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_frameColors, rangeFrame.colors.data(), numBoxes * sizeof(Color), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_frameRanges, rangeFrame.ranges.data(), numBoxes * sizeof(float), cudaMemcpyHostToDevice));

    CHECK(cudaEventRecord(appendStart));
    if (!appendKeptGPU(d_framePoints, d_frameColors, d_frameRanges, numBoxes,
                       d_mapPoints, d_mapColors, capacity, mapCount)) return 1;
    CHECK(cudaEventRecord(appendEnd));
    CHECK(cudaEventSynchronize(appendEnd));
    CHECK(cudaGetLastError());
    float ms = 0;
    CHECK(cudaEventElapsedTime(&ms, appendStart, appendEnd));
    appendMs.push_back(ms);
    frameMs.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    replayed++;
  }

  printf("GPU: %s\n", gpu.name);
  printf("motion compensation: %s; colour: %s\n", compensate ? "on" : "off", colorDots ? "photos" : "intensity");
  printf("frames replayed: %d of %d", replayed, numFrames);
  if (missing > 0) printf(" (%d not converted)", missing);
  printf("\nmap dots: %d\n", mapCount);
  printf("per frame: median %.1f ms, max %.1f ms (whole frame); append median %.3f ms, max %.3f ms\n",
         median(frameMs), frameMs.empty() ? 0 : *std::max_element(frameMs.begin(), frameMs.end()),
         median(appendMs), appendMs.empty() ? 0 : *std::max_element(appendMs.begin(), appendMs.end()));

  // ---- Check: the map against merge_drive's file, dot by dot, in order ----
  int status = 0;
  if (comparePath) {
    std::vector<Point> filePts;
    std::vector<Color> fileColors;
    if (!readPointCloud(comparePath, filePts, fileColors)) return 1;
    std::vector<Point> mapPts(mapCount);
    std::vector<Color> mapColors(mapCount);
    CHECK(cudaMemcpy(mapPts.data(), d_mapPoints, mapCount * sizeof(Point), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(mapColors.data(), d_mapColors, mapCount * sizeof(Color), cudaMemcpyDeviceToHost));
    const size_t n = std::min(mapPts.size(), filePts.size());
    long long differ = 0;
    for (size_t i = 0; i < n; i++)
      if (memcmp(&mapPts[i], &filePts[i], sizeof(Point)) != 0 ||
          memcmp(&mapColors[i], &fileColors[i], sizeof(Color)) != 0) differ++;
    printf("live map vs %s: %zu dots vs %zu; %lld of %zu differ\n",
           comparePath, mapPts.size(), filePts.size(), differ, n);
    if (mapPts.size() != filePts.size() || differ != 0) status = 1;
  }

  cudaEventDestroy(appendStart);
  cudaEventDestroy(appendEnd);
  cudaFree(d_mapPoints);
  cudaFree(d_mapColors);
  cudaFree(d_framePoints);
  cudaFree(d_frameColors);
  cudaFree(d_frameRanges);
  return status;
}
