// One Waymo range image -> a point cloud in the vehicle frame (pointcloud.h).
// Usage: waymo_to_points <converted folder> <frame> <laser> <output file> [--no-compensation]
// Laser 1 is the top laser. Normally started by run.py.
// Motion compensation (laser 1 only: the only laser with per-box poses; default
// on): each dot goes from the vehicle frame when its box was measured to the
// vehicle frame at the frame instant (per-dot transform kernel, vehicleToWorldGPU).
// Exits with 1 on any error, after printing it to stderr.

#include <cerrno>     // errno, ERANGE
#include <climits>    // INT_MIN, INT_MAX
#include <cstdio>
#include <cstdlib>    // strtol
#include <string>
#include <vector>
#include "generic/color.h"              // Color
#include "generic/point.h"              // Point
#include "generic/pointcloud.h"         // writePointCloud
#include "generic/geometry.h"           // rangeMinReturn
#include "generic/range_image.h"        // SensorModel, RangeFrame
#include "generic/launch.cuh"           // rangeToVehicleGPU, vehicleToWorldGPU
#include "adapters/waymo_frame.h"       // loadWaymoSensor, loadWaymoFrame, loadWaymoPoses,
                                        // loadWaymoCompensation

const int firstLaser = 1;   // Waymo's laser names: 1 top, 2 front, 3 side left,
const int lastLaser = 5;    // 4 side right, 5 rear

int main(int argc, char** argv) {
  const bool noCompensation = argc == 6 && std::string(argv[5]) == "--no-compensation";
  if (argc != 5 && !noCompensation) {
    fprintf(stderr, "usage: %s <converted folder> <frame> <laser> <output file> [--no-compensation]\n", argv[0]);
    return 1;
  }

  // A whole base-10 number with nothing after it, that fits in an int.
  auto parseInt = [](const char* text, int& value) {
    errno = 0;
    char* end = nullptr;
    const long v = strtol(text, &end, 10);
    if (end == text || *end != '\0' || errno == ERANGE || v < INT_MIN || v > INT_MAX) return false;
    value = static_cast<int>(v);
    return true;
  };

  const std::string folder = argv[1];
  const std::string outPath = argv[4];
  int frame = 0, laser = 0;
  if (!parseInt(argv[2], frame)) {
    fprintf(stderr, "frame must be a whole number, got \"%s\"\n", argv[2]);
    return 1;
  }
  if (frame < 0) {
    fprintf(stderr, "frame must be 0 or more, got %d\n", frame);
    return 1;
  }
  if (!parseInt(argv[3], laser)) {
    fprintf(stderr, "laser must be a whole number, got \"%s\"\n", argv[3]);
    return 1;
  }
  if (laser < firstLaser || laser > lastLaser) {
    fprintf(stderr, "laser must be %d to %d, got %d\n", firstLaser, lastLaser, laser);
    return 1;
  }

  // ---- 1. Load the sensor and the frame (loaders print their own errors) ----
  SensorModel sensor;
  RangeFrame rangeFrame;
  if (!loadWaymoSensor(folder.c_str(), laser, sensor)) return 1;
  if (!loadWaymoFrame(folder.c_str(), frame, laser, rangeFrame)) return 1;

  // ---- 2. Range image -> vehicle-frame dots, on the GPU ----
  std::vector<Point> boxPoints;
  if (!rangeToVehicleGPU(sensor, rangeFrame, boxPoints)) return 1;
  const bool compensate = !noCompensation && laser == 1;
  if (compensate) {   // capture time -> frame instant, per dot
    std::vector<WaymoPose> poses;
    std::vector<Transform> captureToFrame;
    std::vector<Point> compensated;
    if (!loadWaymoPoses(folder.c_str(), poses)) return 1;
    if (frame >= static_cast<int>(poses.size())) {
      fprintf(stderr, "frame %d: poses.bin has %zu frames\n", frame, poses.size());
      return 1;
    }
    if (!loadWaymoCompensation(folder.c_str(), frame, laser, poses[frame], sensor.H, sensor.W, captureToFrame)) return 1;
    if (!vehicleToWorldGPU(boxPoints, rangeFrame.ranges, captureToFrame, compensated)) return 1;
    boxPoints.swap(compensated);
  }
  printf("motion compensation: %s\n", compensate ? "on" : (laser == 1 ? "off" : "off (no per-box poses for this laser)"));

  // ---- 3. Drop empty boxes, write (the writer prints its own errors) ----
  const size_t numBoxes = boxPoints.size();
  std::vector<Point> pts;
  std::vector<Color> colors;
  pts.reserve(numBoxes);
  colors.reserve(numBoxes);
  for (size_t box = 0; box < numBoxes; box++) {
    if (!(rangeFrame.ranges[box] > rangeMinReturn)) continue;
    pts.push_back(boxPoints[box]);
    colors.push_back(rangeFrame.colors[box]);
  }
  if (!writePointCloud(outPath.c_str(), pts, colors)) return 1;
  printf("frame %d, laser %d: %d of %d boxes have a return -> saved %s\n",
         frame, laser, static_cast<int>(pts.size()), static_cast<int>(numBoxes), outPath.c_str());
  return 0;
}
