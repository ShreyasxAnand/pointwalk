// The step 9 count check: do our dots land in Waymo's boxes as often as
// Waymo says they should?
// Usage: check_points_in_boxes <converted folder>
// For every converted frame of the top laser and every labelled box of that
// frame (all objects, moving or not), margin 0: count our first-return dots
// inside the box (insideObjectBox) and divide by Waymo's
// num_top_lidar_points_in_box. Over the boxes where Waymo counts at least
// minLabelPoints, prints the median of that ratio and PASS or FAIL against
// [passLow, passHigh].
// Control: the same count with every box mirrored left-right (vehicle x ->
// -x). If the boxes were wrong in a way the mirror hides, the control would
// come out as high as the real run.
// Waymo's count may include second returns; we use the first only.
// Normally started by run.py --count-check. Exits with 1 on any error.

#include <algorithm>  // nth_element
#include <cstdio>
#include <string>
#include <vector>
#include "generic/point.h"              // Point
#include "generic/geometry.h"           // ObjectBox, insideObjectBox, rangeMinReturn
#include "generic/range_image.h"        // SensorModel, RangeFrame
#include "generic/launch.cuh"           // rangeToVehicleGPU, vehicleToWorldGPU, CHECK
#include "adapters/waymo_frame.h"       // loadWaymoSensor, loadWaymoFrame, loadWaymoPoses,
                                        // loadWaymoObjectBoxes, waymoFrameExists

const int laser = 1;                // the top laser: the one Waymo's count is for
const long long minLabelPoints = 20;
const float passLow = 0.7f, passHigh = 1.1f;   // set by the user, 2026-11-28

// The middle value (the lower of the two middles for an even count); reorders values.
float median(std::vector<float>& values) {
  const size_t k = (values.size() - 1) / 2;
  std::nth_element(values.begin(), values.begin() + k, values.end());
  return values[k];
}

// The value a fraction q of the way up (0 smallest, 1 largest); reorders values.
float quantile(std::vector<float>& values, float q) {
  const size_t k = static_cast<size_t>(q * (values.size() - 1));
  std::nth_element(values.begin(), values.begin() + k, values.end());
  return values[k];
}

// The same box mirrored left-right (vehicle x -> -x). With S = diag(-1, 1, 1),
// a dot p is in the mirrored box when S p is in the box:
// S (R S p + t) = (S R S) p + S t, which keeps R a rotation.
ObjectBox mirrorLeftRight(const ObjectBox& box) {
  ObjectBox out = box;
  const float sign[3] = {-1.0f, 1.0f, 1.0f};
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) out.vehicleToBox.R[i][j] = sign[i] * box.vehicleToBox.R[i][j] * sign[j];
    out.vehicleToBox.t[i] = sign[i] * box.vehicleToBox.t[i];
  }
  return out;
}

int main(int argc, char** argv) {
  const bool compensate = !(argc == 3 && std::string(argv[2]) == "--no-compensation");
  if (argc != 2 && compensate) {
    fprintf(stderr, "usage: %s <converted folder> [--no-compensation]\n", argv[0]);
    return 1;
  }
  const std::string folder = argv[1];
  cudaDeviceProp gpu;
  CHECK(cudaGetDeviceProperties(&gpu, 0));

  SensorModel sensor;
  std::vector<WaymoPose> poses;
  std::vector<std::vector<ObjectBox>> boxesOfFrame;
  std::vector<std::string> objectIds;
  std::vector<std::vector<long long>> labelCounts;
  if (!loadWaymoSensor(folder.c_str(), laser, sensor)) return 1;
  if (!loadWaymoPoses(folder.c_str(), poses)) return 1;
  const int numFrames = static_cast<int>(poses.size());
  if (!loadWaymoObjectBoxes(folder.c_str(), numFrames, boxesOfFrame, objectIds, &labelCounts)) return 1;

  std::vector<float> ratios, mirroredRatios;   // ours / Waymo's, boxes with >= minLabelPoints
  long long ours = 0, theirs = 0, mirroredOurs = 0, oursAbove = 0;
  int frames = 0, boxes = 0, smallBoxes = 0;
  RangeFrame rangeFrame;
  std::vector<Point> vehiclePoints, compensatedPoints;
  std::vector<Transform> captureToFrame;
  for (int frame = 0; frame < numFrames; frame++) {
    if (!waymoFrameExists(folder.c_str(), frame, laser)) continue;
    if (!loadWaymoFrame(folder.c_str(), frame, laser, rangeFrame)) return 1;
    if (!rangeToVehicleGPU(sensor, rangeFrame, vehiclePoints)) return 1;
    if (compensate) {   // capture time -> frame instant (the boxes are at the frame instant)
      if (!loadWaymoCompensation(folder.c_str(), frame, laser, poses[frame], sensor.H, sensor.W, captureToFrame)) return 1;
      if (!vehicleToWorldGPU(vehiclePoints, rangeFrame.ranges, captureToFrame, compensatedPoints)) return 1;
      vehiclePoints.swap(compensatedPoints);
    }
    frames++;
    for (size_t b = 0; b < boxesOfFrame[frame].size(); b++) {
      const long long label = labelCounts[frame][b];
      if (label < minLabelPoints) {
        smallBoxes++;
        continue;
      }
      const ObjectBox& box = boxesOfFrame[frame][b];
      const ObjectBox mirrored = mirrorLeftRight(box);
      long long count = 0, mirroredCount = 0;
      for (size_t i = 0; i < vehiclePoints.size(); i++) {
        if (!(rangeFrame.ranges[i] > rangeMinReturn)) continue;
        const Point& p = vehiclePoints[i];
        count += insideObjectBox(p.x, p.y, p.z, box, 0.0f);
        mirroredCount += insideObjectBox(p.x, p.y, p.z, mirrored, 0.0f);
      }
      boxes++;
      ours += count;
      theirs += label;
      mirroredOurs += mirroredCount;
      oursAbove += count > label;
      ratios.push_back(static_cast<float>(count) / static_cast<float>(label));
      mirroredRatios.push_back(static_cast<float>(mirroredCount) / static_cast<float>(label));
    }
  }
  if (ratios.empty()) {
    fprintf(stderr, "no box with %lld or more Waymo points in %d frames\n", minLabelPoints, frames);
    return 1;
  }

  const float med = median(ratios);
  const float q25 = quantile(ratios, 0.25f), q75 = quantile(ratios, 0.75f);
  const float mirroredMed = median(mirroredRatios);
  printf("GPU: %s\n", gpu.name);
  printf("motion compensation: %s\n", compensate ? "on" : "off");
  printf("frames: %d; boxes with >= %lld Waymo points: %d (%d smaller boxes left out)\n",
         frames, minLabelPoints, boxes, smallBoxes);
  printf("dots in those boxes: ours %lld, Waymo's %lld; boxes where ours > Waymo's: %lld\n",
         ours, theirs, oursAbove);
  printf("ours / Waymo's per box: median %.4f (quartiles %.4f, %.4f)\n", med, q25, q75);
  printf("control, boxes mirrored left-right: median %.4f, dots %lld\n", mirroredMed, mirroredOurs);
  const bool pass = med >= passLow && med <= passHigh;
  printf("%s: median %.4f %s [%.1f, %.1f]\n", pass ? "PASS" : "FAIL", med, pass ? "inside" : "outside",
         passLow, passHigh);
  return pass ? 0 : 1;
}
