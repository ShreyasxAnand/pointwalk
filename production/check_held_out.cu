// The step 8 check: does the merged cloud agree with a frame it was built without?
// Usage: check_held_out <converted folder> <merged file, built with that frame held back> <frame>
// Draws the merged cloud as a 360 depth picture from the held-back frame's
// sensor, then compares each of that frame's returns with the picture's
// depth in the box its own dot lands in. Prints the median difference in cm
// and how many boxes were compared. Normally started by run.py --check.
// Exits with 1 on any error, after printing it to stderr.

#include <algorithm>  // nth_element
#include <cerrno>     // errno, ERANGE
#include <climits>    // INT_MAX
#include <cmath>      // fabsf
#include <cstdio>
#include <cstdlib>    // strtol
#include <string>
#include <vector>
#include "generic/color.h"              // Color
#include "generic/point.h"              // Point
#include "generic/pointcloud.h"         // readPointCloud
#include "generic/geometry.h"           // Transform, composeTransforms, invertTransform,
                                        // sphericalToSensor, sensorToPano, rangeMinReturn
#include "generic/range_image.h"        // SensorModel, RangeFrame
#include "generic/launch.cuh"           // panoDepthGPU, panoEmpty, CHECK
#include "adapters/waymo_frame.h"       // loadWaymoSensor, loadWaymoFrame, loadWaymoPoses, waymoPositionOf
#include "adapters/waymo_adapter.h"     // waymoVehicleToWorld

const int laser = 1;               // the top laser, as in merge_drive
const int panoW = 2650;            // one column as wide as a range-image column
const int panoH = 1325;            // square boxes: 180 / 1325 = 360 / 2650 degrees

// The middle value (the lower of the two middles for an even count); reorders values.
float median(std::vector<float>& values) {
  const size_t k = (values.size() - 1) / 2;
  std::nth_element(values.begin(), values.begin() + k, values.end());
  return values[k];
}

int main(int argc, char** argv) {
  if (argc != 4) {
    fprintf(stderr, "usage: %s <converted folder> <merged file> <held-back frame>\n", argv[0]);
    return 1;
  }
  const std::string folder = argv[1];
  const std::string mergedPath = argv[2];
  errno = 0;
  char* end = nullptr;
  const long v = strtol(argv[3], &end, 10);
  if (end == argv[3] || *end != '\0' || errno == ERANGE || v < 0 || v > INT_MAX) {
    fprintf(stderr, "frame must be a whole number, 0 or more, got \"%s\"\n", argv[3]);
    return 1;
  }
  const int frame = static_cast<int>(v);

  // ---- 1. The held-back frame and where its sensor was ----
  SensorModel sensor;
  RangeFrame rangeFrame;
  std::vector<WaymoPose> poses;
  if (!loadWaymoSensor(folder.c_str(), laser, sensor)) return 1;
  if (!loadWaymoPoses(folder.c_str(), poses)) return 1;
  if (frame >= static_cast<int>(poses.size())) {
    fprintf(stderr, "frame %d: the drive has frames 0 to %d\n", frame, static_cast<int>(poses.size()) - 1);
    return 1;
  }
  if (!loadWaymoFrame(folder.c_str(), frame, laser, rangeFrame)) return 1;
  double origin[3];
  waymoPositionOf(poses[0], origin);               // the same origin as merge_drive
  Transform vehicleToWorld, sensorToWorld, worldToSensor;
  waymoVehicleToWorld(poses[frame], origin, vehicleToWorld);
  composeTransforms(sensor.mount, vehicleToWorld, sensorToWorld);   // sensor -> vehicle -> world
  invertTransform(sensorToWorld, worldToSensor);

  // ---- 2. The merged cloud, drawn from that sensor ----
  std::vector<Point> pts;
  std::vector<Color> colors;
  if (!readPointCloud(mergedPath.c_str(), pts, colors)) return 1;
  std::vector<float> depth;
  if (!panoDepthGPU(pts, worldToSensor, panoW, panoH, depth)) return 1;

  // ---- 3. Each return of the frame: its own range vs the picture's depth ----
  std::vector<float> gaps;        // |depth - range|, metres
  int returns = 0, emptyBox = 0;
  for (int row = 0; row < sensor.H; row++) {
    for (int col = 0; col < sensor.W; col++) {
      const float range = rangeFrame.ranges[row * sensor.W + col];
      if (!(range > rangeMinReturn)) continue;
      returns++;
      float xs, ys, zs, u, vv, distance;
      sphericalToSensor(sensor.tiltOfRow[row], sensor.turnOfColumn[col], range, xs, ys, zs);
      sensorToPano(xs, ys, zs, panoW, panoH, u, vv, distance);
      int pc = static_cast<int>(u), pr = static_cast<int>(vv);
      if (pc == panoW) pc = 0;           // the same edge rules as panoDepthKernel
      if (pr == panoH) pr = panoH - 1;
      const float d = depth[static_cast<size_t>(pr) * panoW + pc];
      if (d >= panoEmpty) { emptyBox++; continue; }
      gaps.push_back(fabsf(d - range));
    }
  }
  if (gaps.empty()) {
    fprintf(stderr, "no box could be compared (%d returns, %d in empty picture boxes)\n", returns, emptyBox);
    return 1;
  }

  printf("held-back frame %d, merged cloud %zu dots, picture %d x %d\n", frame, pts.size(), panoW, panoH);
  printf("returns in the frame: %d; compared: %zu; in a picture box with no merged dot: %d\n",
         returns, gaps.size(), emptyBox);
  printf("median |difference|: %.2f cm\n", median(gaps) * 100.0f);
  return 0;
}
