// Every frame of a drive -> one world-frame point cloud (origin: frame 0's vehicle position).
// Usage: merge_drive <converted folder> <output file> [held-back frame] [--static] [--color] [--no-compensation]
//        [--all-lasers] [--drop-ego]   (laser 1 only by default; lasers 2-5 come motion-compensated from Waymo)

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
#include "generic/launch.cuh"           // rangeToVehicleGPU, applyTransformsGPU, dropInObjectBoxesGPU,
                                        // colorFromPhotosGPU, CHECK
#include "generic/photo.h"              // Photo
#include "generic/moving_objects.h"     // movingObjectMinTravel
#include "adapters/waymo_frame.h"       // loadWaymoSensor/Frame/Poses/Cameras/Photo, waymoPositionOf,
                                        // waymoFrameExists, loadWaymoMovingObjectBoxes
#include "adapters/waymo_adapter.h"     // waymoVehicleToWorld

const int topLaser = 1;    // the only laser with per-box poses (compensation)
const int lastLaser = 5;

int main(int argc, char** argv) {
  bool staticScene = false, colorDots = false;
  bool compensate = true;          // per-dot capture time -> frame instant
  bool allLasers = false;
  bool dropEgo = false;            // drop dots inside our own vehicle's box
  std::vector<const char*> args;   // everything but the flags
  for (int i = 1; i < argc; i++) {
    if (std::string(argv[i]) == "--static") staticScene = true;   // drop dots in moving objects' boxes
    else if (std::string(argv[i]) == "--color") colorDots = true;   // colour dots from the frame's photos
    else if (std::string(argv[i]) == "--no-compensation") compensate = false;
    else if (std::string(argv[i]) == "--all-lasers") allLasers = true;
    else if (std::string(argv[i]) == "--drop-ego") dropEgo = true;
    else args.push_back(argv[i]);
  }
  if (args.size() != 2 && args.size() != 3) {
    fprintf(stderr, "usage: %s <converted folder> <output file> [held-back frame] [--static] [--color] "
            "[--no-compensation] [--all-lasers] [--drop-ego]\n", argv[0]);
    return 1;
  }
  const std::string folder = args[0];
  const std::string outPath = args[1];
  int heldBack = -1;   // -1: no frame held back
  if (args.size() == 3) {
    errno = 0;
    char* end = nullptr;
    const long v = strtol(args[2], &end, 10);
    if (end == args[2] || *end != '\0' || errno == ERANGE || v < 0 || v > INT_MAX) {
      fprintf(stderr, "held-back frame must be a whole number, 0 or more, got \"%s\"\n", args[2]);
      return 1;
    }
    heldBack = static_cast<int>(v);
  }

  cudaDeviceProp gpu;
  CHECK(cudaGetDeviceProperties(&gpu, 0));
  const auto start = std::chrono::steady_clock::now();

  // ---- 1. Once per drive: the sensors, the poses, the world origin ----
  std::vector<int> lasers = {topLaser};
  if (allLasers)
    for (int l = topLaser + 1; l <= lastLaser; l++) lasers.push_back(l);
  std::vector<SensorModel> sensors(lasers.size());
  for (size_t k = 0; k < lasers.size(); k++)
    if (!loadWaymoSensor(folder.c_str(), lasers[k], sensors[k])) return 1;
  std::vector<WaymoPose> poses;
  if (!loadWaymoPoses(folder.c_str(), poses)) return 1;
  const int numFrames = static_cast<int>(poses.size());
  if (heldBack >= numFrames) {
    fprintf(stderr, "held-back frame %d: the drive has frames 0 to %d\n", heldBack, numFrames - 1);
    return 1;
  }
  double origin[3];
  waymoPositionOf(poses[0], origin);
  std::vector<std::vector<ObjectBox>> movingBoxesOfFrame;   // --static only
  int numMoving = 0, numObjects = 0;
  if (staticScene && !loadWaymoMovingObjectBoxes(folder.c_str(), poses, origin, movingObjectMinTravel,
                                                 movingBoxesOfFrame, numMoving, numObjects)) return 1;
  std::vector<CameraModel> cameras;   // --color only, front camera last
  std::vector<int> cameraNames;
  if (colorDots && !loadWaymoCameras(folder.c_str(), cameras, cameraNames)) return 1;

  // ---- 2. Every converted frame: range image -> vehicle -> world, keep returns ----
  std::vector<Point> pts;
  std::vector<Color> colors;
  int merged = 0, missing = 0;
  int missingOther = 0;                                 // --all-lasers: lasers 2-5 images not converted
  std::vector<long long> dotsOfLaser(lasers.size(), 0);
  std::vector<ObjectBox> egoBox(1);
  waymoEgoBox(egoBox[0]);
  std::vector<long long> egoDropsOfLaser(lasers.size(), 0);   // --drop-ego
  long long dropped = 0;   // --static: returns dropped inside moving objects' boxes
  double photoMs = 0, colorMs = 0;   // --color: reading photos; colouring on the GPU
  std::vector<Photo> photos;
  RangeFrame rangeFrame;
  std::vector<Point> vehiclePoints, worldPoints;
  std::vector<Transform> captureToFrame;        // compensation: one per box
  std::vector<Point> compensatedPoints;
  std::vector<Transform> vehicleToWorldOfBox;
  for (int frame = 0; frame < numFrames; frame++) {
    if (frame == heldBack) continue;
    if (!waymoFrameExists(folder.c_str(), frame, topLaser)) {
      missing++;
      continue;
    }
    if (colorDots) {
      const auto t0 = std::chrono::steady_clock::now();
      photos.resize(cameras.size());
      for (size_t k = 0; k < cameras.size(); k++)
        if (!loadWaymoPhoto(folder.c_str(), frame, cameraNames[k], photos[k])) return 1;
      photoMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    Transform vehicleToWorld;
    waymoVehicleToWorld(poses[frame], origin, vehicleToWorld);

    for (size_t k = 0; k < lasers.size(); k++) {
      const int laser = lasers[k];
      const SensorModel& sensor = sensors[k];
      if (laser != topLaser && !waymoFrameExists(folder.c_str(), frame, laser)) {
        missingOther++;
        continue;
      }
      if (!loadWaymoFrame(folder.c_str(), frame, laser, rangeFrame)) return 1;
      if (!rangeToVehicleGPU(sensor, rangeFrame, vehiclePoints)) return 1;
      if (colorDots) {   // colour the raw dots with the mount alone, before compensation
        const auto t1 = std::chrono::steady_clock::now();
        if (!colorFromPhotosGPU(vehiclePoints, rangeFrame.ranges, cameras, photos, rangeFrame.colors)) return 1;
        colorMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
      }
      if (compensate && laser == topLaser) {   // each dot: vehicle at capture time -> vehicle at frame instant
        if (!loadWaymoCompensation(folder.c_str(), frame, laser, poses[frame], sensor.H, sensor.W, captureToFrame)) return 1;
        if (!applyTransformsGPU(vehiclePoints, rangeFrame.ranges, captureToFrame, compensatedPoints)) return 1;
        vehiclePoints.swap(compensatedPoints);
      }
      if (dropEgo) {
        long long before = 0, after = 0;
        for (float r : rangeFrame.ranges) before += r > rangeMinReturn;
        if (!dropInObjectBoxesGPU(vehiclePoints, egoBox, 0.0f, rangeFrame.ranges)) return 1;
        for (float r : rangeFrame.ranges) after += r > rangeMinReturn;
        egoDropsOfLaser[k] += before - after;
      }
      if (staticScene) {
        long long before = 0, after = 0;
        for (float r : rangeFrame.ranges) before += r > rangeMinReturn;
        if (!dropInObjectBoxesGPU(vehiclePoints, movingBoxesOfFrame[frame], objectBoxMargin, rangeFrame.ranges)) return 1;
        for (float r : rangeFrame.ranges) after += r > rangeMinReturn;
        dropped += before - after;
      }

      vehicleToWorldOfBox.assign(vehiclePoints.size(), vehicleToWorld);   // one pose per frame
      if (!applyTransformsGPU(vehiclePoints, rangeFrame.ranges, vehicleToWorldOfBox, worldPoints)) return 1;

      for (size_t box = 0; box < worldPoints.size(); box++) {
        if (!(rangeFrame.ranges[box] > rangeMinReturn)) continue;
        pts.push_back(worldPoints[box]);
        colors.push_back(rangeFrame.colors[box]);
        dotsOfLaser[k]++;
      }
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
  printf("motion compensation: %s\n", compensate ? "on (per-dot lidar_pose; colours from the raw dots and the mount)" : "off");
  printf("frames merged: %d of %d", merged, numFrames);
  if (heldBack >= 0) printf(" (frame %d held back)", heldBack);
  if (missing > 0) printf(" (%d not converted)", missing);
  printf("\ntotal dots: %zu", pts.size());
  if (allLasers) {
    printf(" (");
    for (size_t k = 0; k < lasers.size(); k++) printf("%slaser %d: %lld", k ? ", " : "", lasers[k], dotsOfLaser[k]);
    printf("; lasers 2-5 not compensated here: Waymo stores them already compensated)");
    if (missingOther > 0) printf(" (%d laser 2-5 images not converted)", missingOther);
  }
  printf("\n");
  if (staticScene)
    printf("static: %d of %d objects move (travel > %.2f m); %lld dots dropped in their boxes (margin %.2f m)\n",
           numMoving, numObjects, movingObjectMinTravel, dropped, objectBoxMargin);
  if (dropEgo) {
    printf("ego box (x_W -1.15 to +4.05 m, |y_W| < 1.2 m, any height): dropped");
    for (size_t k = 0; k < lasers.size(); k++) printf("%s laser %d: %lld", k ? "," : "", lasers[k], egoDropsOfLaser[k]);
    printf("\n");
  }
  if (colorDots) {
    printf("color: %zu cameras, order", cameras.size());
    for (int n : cameraNames) printf(" %d", n);
    printf("; %.0f ms reading photos, %.0f ms colouring (both inside the merge time)\n", photoMs, colorMs);
  }
  printf("time: %.0f ms to merge, %.0f ms with writing -> saved %s\n", mergeMs, totalMs, outPath.c_str());
  return 0;
}
