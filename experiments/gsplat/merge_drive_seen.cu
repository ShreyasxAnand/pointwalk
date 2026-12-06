// gsplat experiment (step 11, frozen): a copy of production/merge_drive.cu as it was on
// 2026-12-04, with the step 11 side files (--seen, --frames, --seen-cameras) that production
// no longer has. Without those flags it writes the same cloud as production's merge_drive.
// Build and run through experiments/gsplat/run_export.py (compiled with -I<repo>/production).
//
// Every converted frame of a drive's top laser -> one point cloud in the world frame.
// Usage: merge_drive <converted folder> <output file> [held-back frame] [--static] [--color]
//                    [--seen <seen file>] [--frames <file> --seen-cameras <file>]
// The held-back frame, if given, is left out (for the step 8 check).
// --static (step 9): drop the dots inside the boxes of objects that move
// during the drive, per frame, in the vehicle frame, before vehicleToWorld.
// --color (step 10): colour each frame's dots from that frame's photos, in the
// vehicle frame, before vehicleToWorld; front camera last. A dot no camera
// sees keeps its grey.
// --seen <file> (step 11, with --color): also write one byte per dot (seenfile.h):
// 1 if a photo of its own frame sees it, by the colouring kernel's own test,
// redone on the host. The point-cloud file is the same with or without it.
// --frames <file> --seen-cameras <file> (step 11, depth loss, with --seen): per dot
// its frame number, and which cameras see it (bit camera - 1). seenfile.h.
// Motion compensation (default; --no-compensation turns it off): right after
// rangeToVehicle, each dot goes from the vehicle frame when its box was measured
// (per-box lidar_pose) to the vehicle frame at the frame instant, with the
// per-dot transform kernel (applyTransformsGPU); the drop and the world step then
// run on the compensated dots. The colouring and the seen test (step 10) use the
// raw dots (vehicle frame at capture time) with the mount alone, before
// compensation: the user's choice (2026-11-29), because one pose per photo did
// worse while moving (likely rolling shutter: the cameras fire as the lidar
// sweeps past, so a raw dot and the mount are nearly matched in time; not proven).
// Normally started by run_export.py --merge. Exits with 1 on any error, after printing it to stderr.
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
#include "seenfile.h"                   // writeSeenFile (this folder)
#include "generic/color.h"              // Color
#include "generic/point.h"              // Point
#include "generic/pointcloud.h"         // writePointCloud
#include "generic/geometry.h"           // rangeMinReturn, Transform, applyTransform, cameraToPixel
#include "generic/range_image.h"        // SensorModel, RangeFrame
#include "generic/launch.cuh"           // rangeToVehicleGPU, applyTransformsGPU, dropInObjectBoxesGPU,
                                        // colorFromPhotosGPU, CHECK
#include "generic/photo.h"              // Photo
#include "generic/moving_objects.h"     // movingObjectMinTravel
#include "adapters/waymo_frame.h"       // loadWaymoSensor, loadWaymoFrame, loadWaymoPoses,
                                        // waymoPositionOf, waymoFrameExists,
                                        // loadWaymoMovingObjectBoxes, loadWaymoCameras, loadWaymoPhoto
#include "adapters/waymo_adapter.h"     // waymoVehicleToWorld

const int laser = 1;   // the top laser: the only one with a beam table

// Step 11, host: which photos see this dot? The same test as colorFromPhotoKernel
// (in front by cameraToPixel, then 0 <= u < width and 0 <= v < height), with
// the same functions and no fused multiply-add, so it decides as the kernel does.
// Returns bit (Waymo camera name - 1) for each camera that sees it; 0: none.
unsigned char camerasSeeing(const Point& vehiclePoint, const std::vector<CameraModel>& cameras,
                            const std::vector<int>& cameraNames) {
  unsigned char bits = 0;
  for (size_t k = 0; k < cameras.size(); k++) {
    const CameraModel& camera = cameras[k];
    float xc, yc, zc, u, v;
    applyTransform(vehiclePoint.x, vehiclePoint.y, vehiclePoint.z, camera.toCamera, xc, yc, zc);
    if (!cameraToPixel(xc, yc, zc, camera, u, v)) continue;
    if (u < 0 || u >= camera.width || v < 0 || v >= camera.height) continue;
    bits |= static_cast<unsigned char>(1u << (cameraNames[k] - 1));
  }
  return bits;
}

int main(int argc, char** argv) {
  bool staticScene = false, colorDots = false;
  const char* seenPath = nullptr;   // --seen <file>
  bool compensate = true;           // --no-compensation turns it off
  const char* framesPath = nullptr;        // --frames <file>
  const char* seenCamerasPath = nullptr;   // --seen-cameras <file>
  std::vector<const char*> args;   // everything but --static, --color and --seen <file>
  for (int i = 1; i < argc; i++) {
    if (std::string(argv[i]) == "--static") staticScene = true;
    else if (std::string(argv[i]) == "--color") colorDots = true;
    else if (std::string(argv[i]) == "--seen" && i + 1 < argc) seenPath = argv[++i];
    else if (std::string(argv[i]) == "--no-compensation") compensate = false;
    else if (std::string(argv[i]) == "--frames" && i + 1 < argc) framesPath = argv[++i];
    else if (std::string(argv[i]) == "--seen-cameras" && i + 1 < argc) seenCamerasPath = argv[++i];
    else args.push_back(argv[i]);
  }
  if ((args.size() != 2 && args.size() != 3) || (seenPath && !colorDots) ||
      ((framesPath || seenCamerasPath) && !(framesPath && seenCamerasPath && seenPath))) {
    fprintf(stderr, "usage: %s <converted folder> <output file> [held-back frame] [--static] [--color] "
            "[--seen <seen file>] [--frames <file> --seen-cameras <file>] [--no-compensation] (--seen needs --color; "
            "--frames and --seen-cameras go together, with --seen)\n", argv[0]);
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
  std::vector<unsigned char> seen;   // --seen only: one byte per dot in pts
  std::vector<unsigned short> frameOfDot;          // --frames only
  std::vector<unsigned char> seenCameras;          // --seen-cameras only
  long long numSeen = 0;
  int merged = 0, missing = 0;
  long long dropped = 0;   // --static: returns dropped inside moving objects' boxes
  double photoMs = 0, colorMs = 0;   // --color: reading photos; colouring on the GPU
  std::vector<Photo> photos;
  RangeFrame rangeFrame;
  std::vector<Point> vehiclePoints, worldPoints;
  std::vector<Transform> captureToFrame;        // compensation: one per box
  std::vector<Point> compensatedPoints;
  std::vector<Point> rawPoints;                 // before compensation: for the colours and the seen test
  std::vector<Transform> vehicleToWorldOfBox;
  for (int frame = 0; frame < numFrames; frame++) {
    if (frame == heldBack) continue;
    if (!waymoFrameExists(folder.c_str(), frame, laser)) {
      missing++;
      continue;
    }
    if (!loadWaymoFrame(folder.c_str(), frame, laser, rangeFrame)) return 1;
    if (!rangeToVehicleGPU(sensor, rangeFrame, vehiclePoints)) return 1;
    if (colorDots) {   // step 10 on the raw dots, mount alone (before compensation)
      const auto t0 = std::chrono::steady_clock::now();
      photos.resize(cameras.size());
      for (size_t k = 0; k < cameras.size(); k++)
        if (!loadWaymoPhoto(folder.c_str(), frame, cameraNames[k], photos[k])) return 1;
      const auto t1 = std::chrono::steady_clock::now();
      if (!colorFromPhotosGPU(vehiclePoints, rangeFrame.ranges, cameras, photos, rangeFrame.colors)) return 1;
      photoMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
      colorMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    }
    if (seenPath) rawPoints = vehiclePoints;
    if (compensate) {   // capture time -> frame instant, per dot (the per-dot transform kernel)
      if (!loadWaymoCompensation(folder.c_str(), frame, laser, poses[frame], sensor.H, sensor.W, captureToFrame)) return 1;
      if (!applyTransformsGPU(vehiclePoints, rangeFrame.ranges, captureToFrame, compensatedPoints)) return 1;
      vehiclePoints.swap(compensatedPoints);
    }
    if (staticScene) {
      long long before = 0, after = 0;
      for (float r : rangeFrame.ranges) before += r > rangeMinReturn;
      if (!dropInObjectBoxesGPU(vehiclePoints, movingBoxesOfFrame[frame], objectBoxMargin, rangeFrame.ranges)) return 1;
      for (float r : rangeFrame.ranges) after += r > rangeMinReturn;
      dropped += before - after;
    }

    Transform vehicleToWorld;
    waymoVehicleToWorld(poses[frame], origin, vehicleToWorld);
    vehicleToWorldOfBox.assign(vehiclePoints.size(), vehicleToWorld);   // one pose per frame
    if (!applyTransformsGPU(vehiclePoints, rangeFrame.ranges, vehicleToWorldOfBox, worldPoints)) return 1;

    for (size_t box = 0; box < worldPoints.size(); box++) {
      if (!(rangeFrame.ranges[box] > rangeMinReturn)) continue;
      pts.push_back(worldPoints[box]);
      colors.push_back(rangeFrame.colors[box]);
      if (seenPath) {
        const unsigned char bits = camerasSeeing(rawPoints[box], cameras, cameraNames);   // as the colouring
        const bool s = bits != 0;
        seen.push_back(s ? 1 : 0);
        numSeen += s;
        if (framesPath) {
          frameOfDot.push_back(static_cast<unsigned short>(frame));
          seenCameras.push_back(bits);
        }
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
  if (seenPath && !writeSeenFile(seenPath, seen)) return 1;
  if (framesPath && !writePerDotFile(framesPath, framesFileLabel, frameOfDot.data(), frameOfDot.size(),
                                     sizeof(unsigned short))) return 1;
  if (seenCamerasPath && !writePerDotFile(seenCamerasPath, seenCamerasFileLabel, seenCameras.data(),
                                          seenCameras.size(), 1)) return 1;
  const double totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

  printf("GPU: %s\n", gpu.name);
  printf("motion compensation: %s\n", compensate ? "on (per-dot lidar_pose; colours from the raw dots and the mount)" : "off");
  printf("frames merged: %d of %d", merged, numFrames);
  if (heldBack >= 0) printf(" (frame %d held back)", heldBack);
  if (missing > 0) printf(" (%d not converted)", missing);
  printf("\ntotal dots: %zu\n", pts.size());
  if (staticScene)
    printf("static: %d of %d objects move (travel > %.2f m); %lld dots dropped in their boxes (margin %.2f m)\n",
           numMoving, numObjects, movingObjectMinTravel, dropped, objectBoxMargin);
  if (colorDots) {
    printf("color: %zu cameras, order", cameras.size());
    for (int n : cameraNames) printf(" %d", n);
    printf("; %.0f ms reading photos, %.0f ms colouring (both inside the merge time)\n", photoMs, colorMs);
  }
  if (seenPath) printf("seen: %lld of %zu dots are in a photo of their own frame -> saved %s\n", numSeen, pts.size(), seenPath);
  printf("time: %.0f ms to merge, %.0f ms with writing -> saved %s\n", mergeMs, totalMs, outPath.c_str());
  return 0;
}
