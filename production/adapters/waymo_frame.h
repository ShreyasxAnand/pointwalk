#ifndef POINTWALK_ADAPTERS_WAYMO_FRAME_H
#define POINTWALK_ADAPTERS_WAYMO_FRAME_H

// Converted Waymo files -> SensorModel and RangeFrame (generic/range_image.h).
// The only way into Waymo data: nothing outside adapters/ and waymo/ reads it.
// Both loaders print their own errors and return false on any problem.

#include <cmath>      // sqrtf, fminf, fmaxf
#include <cstdio>     // snprintf, fprintf
#include <map>
#include <string>
#include <vector>
#include "../waymo/waymofile.h"          // readWaymoRange, readWaymoCalibration, readWaymoPoses, WaymoPose,
                                         // readWaymoBoxes, WaymoBox
#include "../generic/range_image.h"      // SensorModel, RangeFrame
#include "../generic/color.h"            // Color
#include "../generic/moving_objects.h"   // findMovingObjects, keepMovingBoxes
#include "waymo_adapter.h"               // waymoTiltOfRow, waymoTurnOfColumn, waymoSensorToVehicle,
                                         // waymoBoxToObjectBox, waymoVehicleToWorld

// Grey = waymoGreyDarkest + waymoGreySpan * sqrt(intensity, clamped to 0..1).
// The root spreads out the many weak returns (~0.1).
const float waymoGreyDarkest = 50.0f;    // the weakest return; keeps every dot visible
const float waymoGreySpan = 205.0f;      // darkest + span = 255, the strongest return

// One box's grey from its intensity.
// In:  intensity (Waymo channel 1, unitless, about 0 to 1).
// Out: a grey Color.
inline Color waymoGreyOfIntensity(float intensity) {
  const float s = sqrtf(fminf(fmaxf(intensity, 0.0f), 1.0f));
  const unsigned char grey = static_cast<unsigned char>(waymoGreyDarkest + waymoGreySpan * s);
  return Color{grey, grey, grey};
}

// The path of one converted range image: <folder>/range/frameFFFF_laserL.bin.
inline void waymoRangePath(char* path, size_t size, const char* folder, int frame, int laser) {
  snprintf(path, size, "%s/range/frame%04d_laser%d.bin", folder, frame, laser);
}

// One laser of a drive -> its SensorModel.
// In:  the converted folder, the laser (1 is the top laser).
// Out: sensor; false, with a message, on any problem.
// H and W come from frame 0's range image: convert.py always writes frame 0,
// and a laser's image size does not change during a drive.
inline bool loadWaymoSensor(const char* folder, int laser, SensorModel& sensor) {
  char calibrationPath[1024];
  snprintf(calibrationPath, sizeof calibrationPath, "%s/calibration.bin", folder);
  std::vector<WaymoLaserCalibration> calibrations;
  if (!readWaymoCalibration(calibrationPath, calibrations)) return false;

  const WaymoLaserCalibration* cal = nullptr;   // looked up by laser name, not file position
  for (const auto& c : calibrations)
    if (c.laser == laser) cal = &c;
  if (!cal) {
    fprintf(stderr, "no calibration for laser %d in %s\n", laser, calibrationPath);
    return false;
  }

  char rangePath[1024];
  waymoRangePath(rangePath, sizeof rangePath, folder, 0, laser);
  WaymoRangeImage image;
  if (!readWaymoRange(rangePath, image)) return false;
  sensor.H = image.H;
  sensor.W = image.W;

  if (!waymoTiltOfRow(*cal, sensor.H, sensor.tiltOfRow)) return false;
  waymoTurnOfColumn(*cal, sensor.W, sensor.turnOfColumn);
  waymoSensorToVehicle(*cal, sensor.mount);
  return true;
}

// One laser at one frame -> its RangeFrame.
// In:  the converted folder, the frame number (from 0), the laser.
// Out: frame: channel 0 as ranges (metres, -1 for no return), a grey per box
//      from channel 1 (white if there is no channel 1); false, with a message,
//      on any problem.
inline bool loadWaymoFrame(const char* folder, int frameNumber, int laser, RangeFrame& frame) {
  char rangePath[1024];
  waymoRangePath(rangePath, sizeof rangePath, folder, frameNumber, laser);
  WaymoRangeImage image;
  if (!readWaymoRange(rangePath, image)) return false;

  frame.H = image.H;
  frame.W = image.W;
  const size_t numBoxes = static_cast<size_t>(image.H) * image.W;
  frame.ranges.resize(numBoxes);
  frame.colors.resize(numBoxes);
  for (size_t box = 0; box < numBoxes; box++) {
    frame.ranges[box] = image.values[box * image.C];
    frame.colors[box] = image.C > 1 ? waymoGreyOfIntensity(image.values[box * image.C + 1])
                                    : Color{255, 255, 255};
  }
  return true;
}

// ===== Step 8: merge frames, vehicle frame -> world frame =====

// Every frame's pose, raw (Waymo axes, doubles).
// In:  the converted folder.
// Out: poses, poses[k] belongs to frame k; false, with a message, on any problem.
inline bool loadWaymoPoses(const char* folder, std::vector<WaymoPose>& poses) {
  char path[1024];
  snprintf(path, sizeof path, "%s/poses.bin", folder);
  if (!readWaymoPoses(path, poses)) return false;
  if (poses.empty()) {
    fprintf(stderr, "%s: no poses\n", path);
    return false;
  }
  return true;
}

// Where the vehicle is in one pose: the matrix's last column.
// In:  one raw pose.
// Out: position, Waymo world axes, metres, doubles.
inline void waymoPositionOf(const WaymoPose& pose, double position[3]) {
  position[0] = pose.vehicleToWorld[3];
  position[1] = pose.vehicleToWorld[7];
  position[2] = pose.vehicleToWorld[11];
}

// Is there a converted range image for this frame and laser?
// In:  the converted folder, the frame, the laser.
// Out: true if the file can be opened.
inline bool waymoFrameExists(const char* folder, int frame, int laser) {
  char path[1024];
  waymoRangePath(path, sizeof path, folder, frame, laser);
  FILE* f = fopen(path, "rb");
  if (!f) return false;
  fclose(f);
  return true;
}

// ===== Step 9: static scene, drop dots inside moving objects' boxes =====

// Every labelled object box of a drive, frame by frame, as ObjectBoxes.
// In:  the converted folder (boxes.bin), the drive's number of frames.
// Out: boxesOfFrame: numFrames lists, boxesOfFrame[f] = frame f's boxes
//      (vehicle frame of f); objectIds: objectIds[n] is the Waymo id of object
//      number n, numbered in order of first appearance; labelPointCounts, if
//      given: the same shape as boxesOfFrame, the labeller's count of top-laser
//      points in each box (num_top_lidar_points_in_box).
//      false, with a message, on any problem (a box's frame outside 0 .. numFrames - 1).
inline bool loadWaymoObjectBoxes(const char* folder, int numFrames,
                                 std::vector<std::vector<ObjectBox>>& boxesOfFrame,
                                 std::vector<std::string>& objectIds,
                                 std::vector<std::vector<long long>>* labelPointCounts = nullptr) {
  char path[1024];
  snprintf(path, sizeof path, "%s/boxes.bin", folder);
  std::vector<WaymoBox> raw;
  if (!readWaymoBoxes(path, raw)) return false;

  std::vector<std::vector<ObjectBox>> byFrame(numFrames > 0 ? numFrames : 0);
  std::vector<std::vector<long long>> counts(byFrame.size());
  std::vector<std::string> ids;
  std::map<std::string, int> numberOf;
  for (const WaymoBox& b : raw) {
    if (b.frame < 0 || b.frame >= numFrames) {
      fprintf(stderr, "%s: a box of object %s is in frame %d, the drive has frames 0 to %d\n",
              path, b.objectId.c_str(), b.frame, numFrames - 1);
      return false;
    }
    auto found = numberOf.find(b.objectId);
    if (found == numberOf.end()) {
      found = numberOf.emplace(b.objectId, static_cast<int>(ids.size())).first;
      ids.push_back(b.objectId);
    }
    ObjectBox box;
    waymoBoxToObjectBox(b, found->second, box);
    byFrame[b.frame].push_back(box);
    counts[b.frame].push_back(b.numTopLidarPoints);
  }
  boxesOfFrame.swap(byFrame);
  objectIds.swap(ids);
  if (labelPointCounts) labelPointCounts->swap(counts);
  return true;
}

// The boxes to drop for each frame: those of objects that move during the drive.
// In:  the converted folder, every frame's raw pose, the world origin (as
//      merge_drive picks it), minTravel (metres, findMovingObjects).
// Out: movingBoxesOfFrame: one list per frame (vehicle frame of that frame),
//      moving objects only; numMoving, numObjects: how many objects move, of
//      how many. false, with a message, on any problem.
inline bool loadWaymoMovingObjectBoxes(const char* folder, const std::vector<WaymoPose>& poses,
                                       const double origin[3], float minTravel,
                                       std::vector<std::vector<ObjectBox>>& movingBoxesOfFrame,
                                       int& numMoving, int& numObjects) {
  const int numFrames = static_cast<int>(poses.size());
  std::vector<std::vector<ObjectBox>> boxesOfFrame;
  std::vector<std::string> objectIds;
  if (!loadWaymoObjectBoxes(folder, numFrames, boxesOfFrame, objectIds)) return false;
  std::vector<Transform> vehicleToWorldOfFrame(numFrames);
  for (int f = 0; f < numFrames; f++) waymoVehicleToWorld(poses[f], origin, vehicleToWorldOfFrame[f]);
  std::vector<bool> moving;
  std::vector<float> travel;
  if (!findMovingObjects(boxesOfFrame, vehicleToWorldOfFrame, static_cast<int>(objectIds.size()),
                         minTravel, moving, travel)) return false;
  movingBoxesOfFrame.resize(numFrames);
  for (int f = 0; f < numFrames; f++) keepMovingBoxes(boxesOfFrame[f], moving, movingBoxesOfFrame[f]);
  numObjects = static_cast<int>(objectIds.size());
  numMoving = 0;
  for (bool m : moving) numMoving += m;
  return true;
}

#endif
