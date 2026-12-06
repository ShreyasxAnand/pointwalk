#ifndef POINTWALK_ADAPTERS_WAYMO_FRAME_H
#define POINTWALK_ADAPTERS_WAYMO_FRAME_H

// Loaders: converted Waymo files -> SensorModel, RangeFrame, poses, boxes, cameras, photos.
// The only way into Waymo data. Every loader prints its own error and returns false on any problem.

#include <cmath>      // sqrtf, fminf, fmaxf
#include <cstdio>     // snprintf, fprintf
#include <map>
#include <string>
#include <vector>
#include "../waymo/waymofile.h"          // readWaymo* and the Waymo* raw types
#include "../generic/range_image.h"      // SensorModel, RangeFrame
#include "../generic/color.h"            // Color
#include "../generic/moving_objects.h"   // findMovingObjects, keepMovingBoxes
#include "../generic/photo.h"            // Photo, ReferencePixel
#include "waymo_adapter.h"               // waymo* conversions

// Grey = darkest + span * sqrt(intensity clamped to 0..1); the root spreads out weak returns.
const float waymoGreyDarkest = 50.0f;    // the weakest return; keeps every dot visible
const float waymoGreySpan = 205.0f;      // darkest + span = 255, the strongest return

// Grey Color from Waymo intensity (channel 1, unitless, about 0 to 1).
inline Color waymoGreyOfIntensity(float intensity) {
  const float s = sqrtf(fminf(fmaxf(intensity, 0.0f), 1.0f));
  const unsigned char grey = static_cast<unsigned char>(waymoGreyDarkest + waymoGreySpan * s);
  return Color{grey, grey, grey};
}

// <folder>/range/frameFFFF_laserL.bin
inline void waymoRangePath(char* path, size_t size, const char* folder, int frame, int laser) {
  snprintf(path, size, "%s/range/frame%04d_laser%d.bin", folder, frame, laser);
}

// One laser's SensorModel (laser 1 is the top; 2-5 have no beam table). H and W come from frame 0's range image,
// which convert.py always writes; a laser's image size is fixed for a drive.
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

  if (cal->beamValues.empty()) waymoSideLidarTilt(*cal, sensor.H, sensor.tiltOfRow);
  else if (!waymoTopLidarTilt(*cal, sensor.H, sensor.tiltOfRow)) return false;
  waymoTurnOfColumn(*cal, sensor.W, sensor.turnOfColumn);
  waymoSensorToVehicle(*cal, sensor.mount);
  return true;
}

// One laser at one frame: ranges from channel 0 (metres, -1 = no return), grey from
// channel 1 (white if there is none).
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

// ===== Vehicle frame -> world frame =====

// Every frame's raw pose (Waymo axes, doubles); poses[k] is frame k. False if none.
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

// The vehicle's position in a raw pose (Waymo world axes, metres).
inline void waymoPositionOf(const WaymoPose& pose, double position[3]) {
  position[0] = pose.vehicleToWorld[3];
  position[1] = pose.vehicleToWorld[7];
  position[2] = pose.vehicleToWorld[11];
}

// True if this frame's range image file can be opened.
inline bool waymoFrameExists(const char* folder, int frame, int laser) {
  char path[1024];
  waymoRangePath(path, sizeof path, folder, frame, laser);
  FILE* f = fopen(path, "rb");
  if (!f) return false;
  fclose(f);
  return true;
}

// ===== Moving objects =====

// Every labelled box per frame (vehicle frame of f); objectIds[n] = Waymo id of object n, by first
// appearance; labelPointCounts (optional) = num_top_lidar_points_in_box. False if a frame is out of range.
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

// Per frame, the boxes of objects that travel at least minTravel metres in the drive (to drop);
// also how many objects move, of how many.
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

// ===== Cameras =====

const int waymoFrontCamera = 1;   // Waymo's name for the front camera

// Every camera, front camera last so it wins where photos overlap; the rest by Waymo name.
// cameraNames[k] is Waymo's name of cameras[k].
inline bool loadWaymoCameras(const char* folder, std::vector<CameraModel>& cameras,
                             std::vector<int>& cameraNames) {
  char path[1024];
  snprintf(path, sizeof path, "%s/camera_calibration.bin", folder);
  std::vector<WaymoCameraCalibration> raw;
  if (!readWaymoCameraCalibration(path, raw)) return false;
  std::vector<CameraModel> out;
  std::vector<int> names;
  const WaymoCameraCalibration* front = nullptr;
  for (const WaymoCameraCalibration& c : raw) {   // the file is sorted by name
    if (c.camera == waymoFrontCamera) { front = &c; continue; }
    CameraModel m;
    waymoCameraModel(c, m);
    out.push_back(m);
    names.push_back(c.camera);
  }
  if (!front) {
    fprintf(stderr, "%s: no front camera (%d)\n", path, waymoFrontCamera);
    return false;
  }
  CameraModel m;
  waymoCameraModel(*front, m);
  out.push_back(m);
  names.push_back(front->camera);
  cameras.swap(out);
  cameraNames.swap(names);
  return true;
}

// <folder>/camera/frameFFFF_cameraC.bin
inline void waymoPhotoPath(char* path, size_t size, const char* folder, int frame, int camera) {
  snprintf(path, size, "%s/camera/frame%04d_camera%d.bin", folder, frame, camera);
}

// One camera's photo (camera = Waymo's name) at one frame.
inline bool loadWaymoPhoto(const char* folder, int frame, int camera, Photo& photo) {
  char path[1024];
  waymoPhotoPath(path, sizeof path, folder, frame, camera);
  WaymoPhoto raw;
  if (!readWaymoPhoto(path, raw)) return false;
  photo.width = raw.width;
  photo.height = raw.height;
  photo.pixels.resize(static_cast<size_t>(raw.width) * raw.height);
  for (size_t i = 0; i < photo.pixels.size(); i++)
    photo.pixels[i] = Color{raw.rgb[3 * i], raw.rgb[3 * i + 1], raw.rgb[3 * i + 2]};
  return true;
}

// Waymo's own pixels, 2 per range-image box: pixels[2 * box + k]; camera indexes cameraNames,
// -1 for none. Also returns the range image's H and W.
inline bool loadWaymoReferencePixels(const char* folder, int frame, int laser,
                                     const std::vector<int>& cameraNames,
                                     std::vector<ReferencePixel>& pixels, int& H, int& W) {
  char path[1024];
  snprintf(path, sizeof path, "%s/range/frame%04d_laser%d_campix.bin", folder, frame, laser);
  WaymoCameraPixels raw;
  if (!readWaymoCameraPixels(path, raw)) return false;
  const size_t numBoxes = static_cast<size_t>(raw.H) * raw.W;
  std::vector<ReferencePixel> out(2 * numBoxes);
  for (size_t box = 0; box < numBoxes; box++) {
    for (int k = 0; k < 2; k++) {
      const float* v = &raw.values[box * 6 + 3 * k];   // camera, x, y
      const int name = static_cast<int>(v[0]);
      int index = -1;
      for (size_t c = 0; c < cameraNames.size(); c++)
        if (cameraNames[c] == name) index = static_cast<int>(c);
      if (name != 0 && index < 0) {
        fprintf(stderr, "%s: box %zu names camera %d, which has no calibration\n", path, box, name);
        return false;
      }
      out[2 * box + k] = ReferencePixel{index, v[1], v[2]};
    }
  }
  pixels.swap(out);
  H = raw.H;
  W = raw.W;
  return true;
}

// ===== Motion compensation =====

// Per range-image box: vehicle at capture time -> vehicle at the frame instant
// (waymoCaptureToFrameVehicle). Only laser 1 has per-box poses.
inline bool loadWaymoCompensation(const char* folder, int frame, int laser, const WaymoPose& framePose,
                                  int H, int W, std::vector<Transform>& captureToFrame) {
  char path[1024];
  snprintf(path, sizeof path, "%s/range/frame%04d_laser%d_pose.bin", folder, frame, laser);
  WaymoLidarPose pose;
  if (!readWaymoLidarPose(path, pose)) return false;
  if (pose.H != H || pose.W != W || pose.C != 6) {
    fprintf(stderr, "%s: %d x %d x %d, the range image is %d x %d (x 6 needed)\n", path, pose.H, pose.W, pose.C, H, W);
    return false;
  }
  captureToFrame.resize(static_cast<size_t>(H) * W);
  for (size_t box = 0; box < captureToFrame.size(); box++)
    waymoCaptureToFrameVehicle(framePose, &pose.values[box * 6], captureToFrame[box]);
  return true;
}

// Not used. Copies of cameras whose toCamera is vehicle at the frame instant -> camera at
// photo time (waymoFrameVehicleToCamera with each photo's own pose).
inline bool loadWaymoPhotoCameras(const char* folder, int frame, const std::vector<CameraModel>& cameras,
                                  const std::vector<int>& cameraNames, const WaymoPose& framePose,
                                  std::vector<CameraModel>& photoCameras) {
  char path[1024];
  snprintf(path, sizeof path, "%s/camera_calibration.bin", folder);
  std::vector<WaymoCameraCalibration> cal;
  if (!readWaymoCameraCalibration(path, cal)) return false;
  photoCameras = cameras;
  for (size_t k = 0; k < cameras.size(); k++) {
    const WaymoCameraCalibration* c = nullptr;
    for (const WaymoCameraCalibration& one : cal)
      if (one.camera == cameraNames[k]) c = &one;
    if (!c) {
      fprintf(stderr, "%s: no camera %d\n", path, cameraNames[k]);
      return false;
    }
    waymoPhotoPath(path, sizeof path, folder, frame, cameraNames[k]);
    WaymoPhoto header;
    if (!readWaymoPhotoHeader(path, header)) return false;
    waymoFrameVehicleToCamera(framePose, header.vehicleToWorld, c->extrinsic, photoCameras[k].toCamera);
  }
  return true;
}

#endif
