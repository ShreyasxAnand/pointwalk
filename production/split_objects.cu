// Every frame of a drive -> an objects file (each labelled object's dots in its box frame, and its path)
// and a world-frame cloud of the remaining dots (origin: frame 0's vehicle position).
// Usage: split_objects <converted folder> <objects file> <background cloud> [--color] [--no-compensation]
//        [--all-lasers] [--drop-ego]

#include <algorithm>  // max
#include <chrono>
#include <climits>    // INT_MAX
#include <cmath>      // fabsf
#include <cstdio>
#include <string>
#include <vector>
#include "generic/color.h"              // Color
#include "generic/point.h"              // Point
#include "generic/pointcloud.h"         // writePointCloud
#include "generic/objectfile.h"         // ObjectSet, writeObjects
#include "generic/geometry.h"           // rangeMinReturn, Transform, ObjectBox, boxToWorld, objectBoxMargin
#include "generic/range_image.h"        // SensorModel, RangeFrame
#include "generic/launch.cuh"           // rangeToVehicleGPU, applyTransformsGPU, dropInObjectBoxesGPU,
                                        // objectBoxOfDotsGPU, colorFromPhotosGPU, CHECK
#include "generic/photo.h"              // Photo
#include "adapters/waymo_frame.h"       // loadWaymoSensor/Frame/Poses/Cameras/Photo/ObjectBoxes/Compensation,
                                        // waymoPositionOf, waymoFrameExists
#include "adapters/waymo_adapter.h"     // waymoVehicleToWorld, waymoEgoBox

const int topLaser = 1;    // the only laser with per-box poses (compensation)
const int lastLaser = 5;

int main(int argc, char** argv) {
  bool colorDots = false, allLasers = false, dropEgo = false;
  bool compensate = true;          // per-dot capture time -> frame instant
  std::vector<const char*> args;   // everything but the flags
  for (int i = 1; i < argc; i++) {
    if (std::string(argv[i]) == "--color") colorDots = true;
    else if (std::string(argv[i]) == "--no-compensation") compensate = false;
    else if (std::string(argv[i]) == "--all-lasers") allLasers = true;
    else if (std::string(argv[i]) == "--drop-ego") dropEgo = true;
    else args.push_back(argv[i]);
  }
  if (args.size() != 3) {
    fprintf(stderr, "usage: %s <converted folder> <objects file> <background cloud> [--color] "
            "[--no-compensation] [--all-lasers] [--drop-ego]\n", argv[0]);
    return 1;
  }
  const std::string folder = args[0];
  const std::string objectsPath = args[1];
  const std::string cloudPath = args[2];

  cudaDeviceProp gpu;
  CHECK(cudaGetDeviceProperties(&gpu, 0));
  const auto start = std::chrono::steady_clock::now();

  // ---- 1. Once per drive: the sensors, the poses, the world origin, every frame's boxes ----
  std::vector<int> lasers = {topLaser};
  if (allLasers)
    for (int l = topLaser + 1; l <= lastLaser; l++) lasers.push_back(l);
  std::vector<SensorModel> sensors(lasers.size());
  for (size_t k = 0; k < lasers.size(); k++)
    if (!loadWaymoSensor(folder.c_str(), lasers[k], sensors[k])) return 1;
  std::vector<WaymoPose> poses;
  if (!loadWaymoPoses(folder.c_str(), poses)) return 1;
  const int numFrames = static_cast<int>(poses.size());
  double origin[3];
  waymoPositionOf(poses[0], origin);
  std::vector<std::vector<ObjectBox>> boxesOfFrame;
  std::vector<std::string> objectIds;
  if (!loadWaymoObjectBoxes(folder.c_str(), numFrames, boxesOfFrame, objectIds)) return 1;
  const size_t numObjects = objectIds.size();
  std::vector<CameraModel> cameras;   // --color only, front camera last
  std::vector<int> cameraNames;
  if (colorDots && !loadWaymoCameras(folder.c_str(), cameras, cameraNames)) return 1;

  // One shape and one track per object, same index as ObjectBox.object.
  ObjectSet set;
  set.shapes.resize(numObjects);
  set.tracks.resize(numObjects);
  for (size_t n = 0; n < numObjects; n++) {
    set.shapes[n].type = 0;
    set.shapes[n].halfSize[0] = set.shapes[n].halfSize[1] = set.shapes[n].halfSize[2] = 0.0f;
    set.shapes[n].name = objectIds[n];
    set.tracks[n].shape = static_cast<int>(n);
  }

  // ---- 2. Every converted frame: range image -> vehicle; each dot to its object or to the world cloud ----
  std::vector<Point> pts;       // the background, world frame
  std::vector<Color> colors;
  int split = 0, missing = 0, missingOther = 0;
  long long returns = 0, objectDots = 0, egoDropped = 0;
  float worstGap = 0.0f;        // object dot through its path entry vs straight to world, metres
  long long gapsOverMm = 0;
  double photoMs = 0, colorMs = 0, ownerMs = 0;
  std::vector<ObjectBox> egoBox(1);
  waymoEgoBox(egoBox[0]);
  std::vector<Photo> photos;
  RangeFrame rangeFrame;
  std::vector<Point> vehiclePoints, worldPoints, compensatedPoints, boxPoints;
  std::vector<int> owners;
  std::vector<Transform> captureToFrame, vehicleToWorldOfBox;
  for (int frame = 0; frame < numFrames; frame++) {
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

    // This frame's path entry for every object it shows.
    const std::vector<ObjectBox>& frameBoxes = boxesOfFrame[frame];
    for (const ObjectBox& box : frameBoxes) {
      PathEntry entry;
      entry.frame = frame;
      entry.time = static_cast<double>(poses[frame].timestamp - poses[0].timestamp) / 1e6;
      boxToWorld(box, vehicleToWorld, entry.boxToWorld);
      set.tracks[box.object].entries.push_back(entry);
      ObjectShape& shape = set.shapes[box.object];
      shape.type = box.type;
      for (int a = 0; a < 3; a++) shape.halfSize[a] = std::max(shape.halfSize[a], box.halfSize[a]);
    }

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
        egoDropped += before - after;
      }

      const auto t2 = std::chrono::steady_clock::now();
      if (!objectBoxOfDotsGPU(vehiclePoints, rangeFrame.ranges, frameBoxes, objectBoxMargin, owners, boxPoints)) return 1;
      ownerMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count();
      vehicleToWorldOfBox.assign(vehiclePoints.size(), vehicleToWorld);   // one pose per frame
      if (!applyTransformsGPU(vehiclePoints, rangeFrame.ranges, vehicleToWorldOfBox, worldPoints)) return 1;

      for (size_t box = 0; box < worldPoints.size(); box++) {
        if (!(rangeFrame.ranges[box] > rangeMinReturn)) continue;
        returns++;
        const int owner = owners[box];
        if (owner < 0) {
          pts.push_back(worldPoints[box]);
          colors.push_back(rangeFrame.colors[box]);
          continue;
        }
        ObjectShape& shape = set.shapes[owner];
        const std::vector<PathEntry>& entries = set.tracks[owner].entries;
        shape.dots.push_back(boxPoints[box]);
        shape.colors.push_back(rangeFrame.colors[box]);
        shape.steps.push_back(static_cast<int>(entries.size()) - 1);   // this frame's entry is the last
        objectDots++;
        // Round trip: the stored dot through its path entry must land where the dot went straight to world.
        float x, y, z;
        applyTransform(boxPoints[box].x, boxPoints[box].y, boxPoints[box].z, entries.back().boxToWorld, x, y, z);
        const float gap = std::max(fabsf(x - worldPoints[box].x),
                                   std::max(fabsf(y - worldPoints[box].y), fabsf(z - worldPoints[box].z)));
        worstGap = std::max(worstGap, gap);
        gapsOverMm += gap > 0.001f;
      }
    }
    split++;
  }
  if (split == 0) {
    fprintf(stderr, "%s: no frame to split\n", folder.c_str());
    return 1;
  }
  if (pts.size() > static_cast<size_t>(INT_MAX)) {
    fprintf(stderr, "%zu dots: more than the point-cloud file can hold\n", pts.size());
    return 1;
  }
  const double splitMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

  // ---- 3. Write (the writers print their own errors) ----
  if (!writeObjects(objectsPath.c_str(), set)) return 1;
  if (!writePointCloud(cloudPath.c_str(), pts, colors)) return 1;
  const double totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

  // ---- 4. Report ----
  const char* typeNames[5] = {"unknown", "vehicle", "pedestrian", "sign", "cyclist"};
  long long objectsOfType[5] = {0}, dotsOfType[5] = {0}, emptyOfType[5] = {0};
  for (const ObjectShape& s : set.shapes) {
    const int t = s.type >= 0 && s.type <= 4 ? s.type : 0;
    objectsOfType[t]++;
    dotsOfType[t] += static_cast<long long>(s.dots.size());
    emptyOfType[t] += s.dots.empty();
  }
  printf("GPU: %s\n", gpu.name);
  printf("motion compensation: %s\n", compensate ? "on (per-dot lidar_pose; colours from the raw dots and the mount)" : "off");
  printf("frames split: %d of %d", split, numFrames);
  if (missing > 0) printf(" (%d not converted)", missing);
  if (missingOther > 0) printf(" (%d laser 2-5 images not converted)", missingOther);
  printf("; lasers: %zu\n", lasers.size());
  if (dropEgo) printf("ego box: %lld dots dropped\n", egoDropped);
  printf("returns: %lld = %lld object dots + %zu background dots: %s\n", returns, objectDots, pts.size(),
         returns == objectDots + static_cast<long long>(pts.size()) ? "every dot is in exactly one" : "MISMATCH");
  printf("objects: %zu (margin %.2f m)\n", numObjects, objectBoxMargin);
  for (int t = 1; t <= 4; t++)
    printf("  %-10s %4lld objects, %9lld dots, %lld with no dot\n", typeNames[t], objectsOfType[t], dotsOfType[t], emptyOfType[t]);
  if (objectsOfType[0] > 0) printf("  %-10s %4lld objects, %9lld dots\n", typeNames[0], objectsOfType[0], dotsOfType[0]);
  printf("round trip (object dot through its path entry vs straight to world): largest gap %.6f m, %lld of %lld over 1 mm\n",
         worstGap, gapsOverMm, objectDots);
  if (colorDots) printf("color: %.0f ms reading photos, %.0f ms colouring\n", photoMs, colorMs);
  printf("time: %.0f ms finding owners (GPU, with copies), %.0f ms to split, %.0f ms with writing\n", ownerMs, splitMs, totalMs);
  printf("saved %s\nsaved %s\n", objectsPath.c_str(), cloudPath.c_str());
  return returns == objectDots + static_cast<long long>(pts.size()) ? 0 : 1;
}
