// The step 8 check: do two frames, each placed in the world by its pose, agree?
// Usage: check_held_out <converted folder> <frame F> <other frame K> [--static]
// Puts frame K's returns in the world frame, draws them as a 360 depth
// picture from frame F's sensor, then compares each of F's returns with the
// picture's depth in the box its own dot lands in. Prints how far apart the
// two frames are, how many boxes were compared, and the median difference
// (absolute and signed) in cm. Normally started by run.py --check F --against K.
// One frame against one, not against the whole merged cloud: a box that
// keeps the nearest of ~200 frames' dots reads short (step 8 log).
// --static (step 9): drop the dots inside moving objects' boxes in BOTH
// frames first, as merge_drive --static does.
// Motion compensation (default; --no-compensation turns it off): both frames'
// dots go to their frame instant first (per-dot lidar_pose), as merge_drive
// does. Frame F's side then compares each compensated dot's distance from F's
// sensor at the frame instant (not the raw range, which was measured from
// where the sensor was at that box's capture time). Off: the raw range, as before.
// Exits with 1 on any error, after printing it to stderr.

#include <algorithm>  // nth_element
#include <cerrno>     // errno, ERANGE
#include <climits>    // INT_MAX
#include <cmath>      // fabsf, sqrt
#include <cstdio>
#include <cstdlib>    // strtol
#include <string>
#include <vector>
#include "generic/point.h"              // Point
#include "generic/geometry.h"           // Transform, composeTransforms, invertTransform,
                                        // sphericalToSensor, sensorToPano, rangeMinReturn
#include "generic/range_image.h"        // SensorModel, RangeFrame
#include "generic/launch.cuh"           // rangeToVehicleGPU, vehicleToWorldGPU, panoDepthGPU, panoEmpty,
                                        // dropInObjectBoxesGPU
#include "generic/moving_objects.h"     // movingObjectMinTravel
#include "adapters/waymo_frame.h"       // loadWaymoSensor, loadWaymoFrame, loadWaymoPoses, waymoPositionOf,
                                        // loadWaymoMovingObjectBoxes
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

// A whole base-10 number, 0 or more, that fits in an int.
bool parseFrame(const char* text, int& value) {
  errno = 0;
  char* end = nullptr;
  const long v = strtol(text, &end, 10);
  if (end == text || *end != '\0' || errno == ERANGE || v < 0 || v > INT_MAX) return false;
  value = static_cast<int>(v);
  return true;
}

int main(int argc, char** argv) {
  bool staticScene = false, compensate = true;
  std::vector<const char*> args;   // everything but --static and --no-compensation
  for (int i = 1; i < argc; i++) {
    if (std::string(argv[i]) == "--static") staticScene = true;
    else if (std::string(argv[i]) == "--no-compensation") compensate = false;
    else args.push_back(argv[i]);
  }
  if (args.size() != 3) {
    fprintf(stderr, "usage: %s <converted folder> <frame F> <other frame K> [--static] [--no-compensation]\n", argv[0]);
    return 1;
  }
  const std::string folder = args[0];
  int frame = 0, other = 0;
  for (int i : {1, 2}) {
    if (!parseFrame(args[i], i == 1 ? frame : other)) {
      fprintf(stderr, "frames must be whole numbers, 0 or more, got \"%s\"\n", args[i]);
      return 1;
    }
  }
  if (frame == other) {
    fprintf(stderr, "frame %d against itself: pick another frame\n", frame);
    return 1;
  }

  // ---- 1. The held-back frame and where its sensor was ----
  SensorModel sensor;
  RangeFrame rangeFrame;
  std::vector<WaymoPose> poses;
  if (!loadWaymoSensor(folder.c_str(), laser, sensor)) return 1;
  if (!loadWaymoPoses(folder.c_str(), poses)) return 1;
  for (int f : {frame, other}) {
    if (f >= static_cast<int>(poses.size())) {
      fprintf(stderr, "frame %d: the drive has frames 0 to %d\n", f, static_cast<int>(poses.size()) - 1);
      return 1;
    }
  }
  if (!loadWaymoFrame(folder.c_str(), frame, laser, rangeFrame)) return 1;
  double origin[3];
  waymoPositionOf(poses[0], origin);               // the same origin as merge_drive
  std::vector<std::vector<ObjectBox>> movingBoxesOfFrame;   // --static only
  int numMoving = 0, numObjects = 0;
  int droppedF = 0, droppedK = 0;
  std::vector<Point> framePoints;   // F's dots, vehicle frame: for the drop, and (compensation) the distances
  std::vector<Transform> captureToFrame;
  std::vector<Point> compensatedPoints;
  if (staticScene || compensate) {
    if (!rangeToVehicleGPU(sensor, rangeFrame, framePoints)) return 1;
  }
  if (compensate) {
    if (!loadWaymoCompensation(folder.c_str(), frame, laser, poses[frame], sensor.H, sensor.W, captureToFrame)) return 1;
    if (!vehicleToWorldGPU(framePoints, rangeFrame.ranges, captureToFrame, compensatedPoints)) return 1;
    framePoints.swap(compensatedPoints);
  }
  if (staticScene) {
    if (!loadWaymoMovingObjectBoxes(folder.c_str(), poses, origin, movingObjectMinTravel,
                                    movingBoxesOfFrame, numMoving, numObjects)) return 1;
    for (float r : rangeFrame.ranges) droppedF += r > rangeMinReturn;
    if (!dropInObjectBoxesGPU(framePoints, movingBoxesOfFrame[frame], objectBoxMargin, rangeFrame.ranges)) return 1;
    for (float r : rangeFrame.ranges) droppedF -= r > rangeMinReturn;
  }
  Transform vehicleToWorld, sensorToWorld, worldToSensor;
  waymoVehicleToWorld(poses[frame], origin, vehicleToWorld);
  composeTransforms(sensor.mount, vehicleToWorld, sensorToWorld);   // sensor -> vehicle -> world
  invertTransform(sensorToWorld, worldToSensor);

  double atFrame[3], atOther[3];
  waymoPositionOf(poses[frame], atFrame);
  waymoPositionOf(poses[other], atOther);
  const double apart = sqrt((atFrame[0] - atOther[0]) * (atFrame[0] - atOther[0]) +
                            (atFrame[1] - atOther[1]) * (atFrame[1] - atOther[1]) +
                            (atFrame[2] - atOther[2]) * (atFrame[2] - atOther[2]));

  // ---- 2. Frame K in the world frame (as merge_drive does), drawn from F's sensor ----
  RangeFrame otherFrame;
  std::vector<Point> vehiclePoints, worldPoints;
  if (!loadWaymoFrame(folder.c_str(), other, laser, otherFrame)) return 1;
  if (!rangeToVehicleGPU(sensor, otherFrame, vehiclePoints)) return 1;
  if (compensate) {
    if (!loadWaymoCompensation(folder.c_str(), other, laser, poses[other], sensor.H, sensor.W, captureToFrame)) return 1;
    if (!vehicleToWorldGPU(vehiclePoints, otherFrame.ranges, captureToFrame, compensatedPoints)) return 1;
    vehiclePoints.swap(compensatedPoints);
  }
  if (staticScene) {
    for (float r : otherFrame.ranges) droppedK += r > rangeMinReturn;
    if (!dropInObjectBoxesGPU(vehiclePoints, movingBoxesOfFrame[other], objectBoxMargin, otherFrame.ranges)) return 1;
    for (float r : otherFrame.ranges) droppedK -= r > rangeMinReturn;
  }
  Transform otherToWorld;
  waymoVehicleToWorld(poses[other], origin, otherToWorld);
  const std::vector<Transform> otherToWorldOfBox(vehiclePoints.size(), otherToWorld);
  if (!vehicleToWorldGPU(vehiclePoints, otherFrame.ranges, otherToWorldOfBox, worldPoints)) return 1;
  std::vector<Point> pts;
  for (size_t box = 0; box < worldPoints.size(); box++)
    if (otherFrame.ranges[box] > rangeMinReturn) pts.push_back(worldPoints[box]);
  std::vector<float> depth;
  if (!panoDepthGPU(pts, worldToSensor, panoW, panoH, depth)) return 1;

  // ---- 3. Each return of the frame: its own range vs the picture's depth ----
  Transform vehicleToSensor;
  invertTransform(sensor.mount, vehicleToSensor);
  std::vector<float> gaps;        // |depth - range|, metres
  std::vector<float> signedGaps;  // depth - range: negative means K's surface is nearer
  int returns = 0, emptyBox = 0;
  for (int row = 0; row < sensor.H; row++) {
    for (int col = 0; col < sensor.W; col++) {
      const float range = rangeFrame.ranges[row * sensor.W + col];
      if (!(range > rangeMinReturn)) continue;
      returns++;
      float xs, ys, zs, u, vv, distance;
      float measured = range;   // what the picture's depth is compared with
      if (compensate) {         // the compensated dot, seen from F's sensor at the frame instant
        const Point& p = framePoints[row * sensor.W + col];
        applyTransform(p.x, p.y, p.z, vehicleToSensor, xs, ys, zs);
        sensorToPano(xs, ys, zs, panoW, panoH, u, vv, distance);
        measured = distance;
      } else {
        sphericalToSensor(sensor.tiltOfRow[row], sensor.turnOfColumn[col], range, xs, ys, zs);
        sensorToPano(xs, ys, zs, panoW, panoH, u, vv, distance);
      }
      int pc = static_cast<int>(u), pr = static_cast<int>(vv);
      if (pc == panoW) pc = 0;           // the same edge rules as panoDepthKernel
      if (pr == panoH) pr = panoH - 1;
      const float d = depth[static_cast<size_t>(pr) * panoW + pc];
      if (d >= panoEmpty) { emptyBox++; continue; }
      gaps.push_back(fabsf(d - measured));
      signedGaps.push_back(d - measured);
    }
  }
  if (gaps.empty()) {
    fprintf(stderr, "no box could be compared (%d returns, %d in empty picture boxes)\n", returns, emptyBox);
    return 1;
  }

  printf("frame %d against frame %d: %.2f m apart, picture %d x %d, %zu dots from frame %d\n",
         frame, other, apart, panoW, panoH, pts.size(), other);
  if (staticScene)
    printf("static: %d of %d objects move; dropped %d dots in frame %d, %d in frame %d\n",
           numMoving, numObjects, droppedF, frame, droppedK, other);
  printf("returns in frame %d: %d; compared: %zu; in a picture box with no dot from frame %d: %d\n",
         frame, returns, gaps.size(), other, emptyBox);
  printf("motion compensation: %s\n", compensate ? "on" : "off");
  printf("median |difference|: %.2f cm\n", median(gaps) * 100.0f);
  printf("median signed difference (picture - range): %.2f cm\n", median(signedGaps) * 100.0f);
  return 0;
}
