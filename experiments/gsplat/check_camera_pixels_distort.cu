// gsplat experiment (step 11, frozen): a copy of production/check_camera_pixels.cu as it was
// on 2026-12-04, with --distort (lens distortion), which production no longer has.
// Build and run through experiments/gsplat/run_export.py (compiled with -I<repo>/production).
//
// The step 10 check: does our projection put each dot where Waymo says it lands?
// Usage: check_camera_pixels <converted folder> <frame> [--distort] [--no-compensation]
// Motion compensation does not apply here: step 10 colours the raw dots (vehicle
// frame at capture time) with the mount alone (the user's choice, 2026-11-29).
// --no-compensation is accepted, so run_export.py can pass it, and changes nothing.
// For every return of the top laser in that frame, and each camera Waymo
// lists for it (lidar_camera_projection: up to two), our (u, v) from
// cameraToPixel against Waymo's (x, y). Prints, in pixels: the median error
// per camera and overall; the signed medians of (u - x) and (v - y); the
// median in three bands by how far Waymo's pixel is from the photo centre
// (inner, middle, outer third of the half diagonal); and the overall median
// against the user's limit (3 px, judged at frame 150, where the car is still).
// Our version 1 has no lens distortion and no rolling shutter; Waymo's pixels
// are whole numbers. All three show up in the error.
// --distort (step 11): our pixel goes through the lens distortion (distortPixel,
// Waymo's k1 k2 p1 p2 k3) before the comparison, to test that distortion model.
// Normally started by run_export.py --pixel-check F. Exits with 1 on an error, 0 otherwise.

#include <algorithm>  // nth_element
#include <cerrno>     // errno, ERANGE
#include <climits>    // INT_MAX
#include <cmath>      // sqrtf
#include <cstdio>
#include <cstdlib>    // strtol
#include <string>
#include <vector>
#include "generic/point.h"              // Point
#include "generic/geometry.h"           // CameraModel, cameraToPixel, applyTransform, rangeMinReturn
#include "generic/photo.h"              // ReferencePixel
#include "generic/range_image.h"        // SensorModel, RangeFrame
#include "generic/launch.cuh"           // rangeToVehicleGPU, applyTransformsGPU, CHECK
#include "lens.h"                       // LensDistortion, distortPixel, loadWaymoLensDistortions (this folder)
#include "adapters/waymo_frame.h"       // loadWaymoSensor, loadWaymoFrame, loadWaymoCameras,
                                        // loadWaymoReferencePixels, loadWaymoLensDistortions

const int laser = 1;              // the top laser: the only one with Waymo pixels converted
const float limitPixels = 3.0f;   // set by the user, 2026-11-28, for frame 150

// The middle value (the lower of the two middles for an even count); reorders values.
float median(std::vector<float>& values) {
  const size_t k = (values.size() - 1) / 2;
  std::nth_element(values.begin(), values.begin() + k, values.end());
  return values[k];
}

int main(int argc, char** argv) {
  bool distort = false, compensate = true, badFlag = argc < 3;
  for (int i = 3; i < argc; i++) {
    if (std::string(argv[i]) == "--distort") distort = true;
    else if (std::string(argv[i]) == "--no-compensation") compensate = false;
    else badFlag = true;
  }
  if (badFlag) {
    fprintf(stderr, "usage: %s <converted folder> <frame> [--distort] [--no-compensation]\n", argv[0]);
    return 1;
  }
  const std::string folder = argv[1];
  errno = 0;
  char* end = nullptr;
  const long f = strtol(argv[2], &end, 10);
  if (end == argv[2] || *end != '\0' || errno == ERANGE || f < 0 || f > INT_MAX) {
    fprintf(stderr, "frame must be a whole number, 0 or more, got \"%s\"\n", argv[2]);
    return 1;
  }
  const int frame = static_cast<int>(f);
  cudaDeviceProp gpu;
  CHECK(cudaGetDeviceProperties(&gpu, 0));

  SensorModel sensor;
  RangeFrame rangeFrame;
  std::vector<Point> vehiclePoints;
  std::vector<CameraModel> cameras;
  std::vector<int> cameraNames;
  std::vector<ReferencePixel> reference;
  int H = 0, W = 0;
  if (!loadWaymoSensor(folder.c_str(), laser, sensor)) return 1;
  if (!loadWaymoFrame(folder.c_str(), frame, laser, rangeFrame)) return 1;
  if (!rangeToVehicleGPU(sensor, rangeFrame, vehiclePoints)) return 1;
  if (!loadWaymoCameras(folder.c_str(), cameras, cameraNames)) return 1;
  std::vector<LensDistortion> lenses;
  if (distort && !loadWaymoLensDistortions(folder.c_str(), cameraNames, lenses)) return 1;
  if (!loadWaymoReferencePixels(folder.c_str(), frame, laser, cameraNames, reference, H, W)) return 1;
  if (H != sensor.H || W != sensor.W) {
    fprintf(stderr, "Waymo's pixels are for a %d x %d range image, the sensor is %d x %d\n", H, W, sensor.H, sensor.W);
    return 1;
  }

  std::vector<std::vector<float>> errorOfCamera(cameras.size());
  std::vector<float> errors, du, dv;
  std::vector<float> band[3];
  int returns = 0, notInFront = 0;
  for (size_t box = 0; box < rangeFrame.ranges.size(); box++) {
    if (!(rangeFrame.ranges[box] > rangeMinReturn)) continue;
    returns++;
    for (int k = 0; k < 2; k++) {
      const ReferencePixel& ref = reference[2 * box + k];
      if (ref.camera < 0) continue;
      const CameraModel& cam = cameras[ref.camera];
      float x, y, z, u, v;
      applyTransform(vehiclePoints[box].x, vehiclePoints[box].y, vehiclePoints[box].z, cam.toCamera, x, y, z);
      if (!cameraToPixel(x, y, z, cam, u, v)) {
        notInFront++;
        continue;
      }
      if (distort) distortPixel(u, v, cam, lenses[ref.camera], u, v);
      const float eu = u - ref.u, ev = v - ref.v;
      const float e = sqrtf(eu * eu + ev * ev);
      errorOfCamera[ref.camera].push_back(e);
      errors.push_back(e);
      du.push_back(eu);
      dv.push_back(ev);
      // How far Waymo's pixel is from the photo centre, as a share of the half diagonal.
      const float ox = ref.u - 0.5f * cam.width, oy = ref.v - 0.5f * cam.height;
      const float share = sqrtf(ox * ox + oy * oy) / (0.5f * sqrtf(float(cam.width) * cam.width + float(cam.height) * cam.height));
      band[std::min(2, static_cast<int>(share * 3.0f))].push_back(e);
    }
  }
  if (errors.empty()) {
    fprintf(stderr, "frame %d: no return with a Waymo pixel in front of our camera (%d returns, %d not in front)\n",
            frame, returns, notInFront);
    return 1;
  }

  printf("GPU: %s\n", gpu.name);
  printf("lens distortion: %s\n", distort ? "applied (k1 k2 p1 p2 k3)" : "not applied");
  printf("motion compensation: not applied (step 10 uses the raw dots and the mount)%s\n",
         compensate ? "" : "; --no-compensation given");
  printf("frame %d: %d returns; %zu (dot, camera) pairs compared; %d where Waymo has a pixel but "
         "cameraToPixel says not in front\n", frame, returns, errors.size(), notInFront);
  for (size_t c = 0; c < cameras.size(); c++)
    if (!errorOfCamera[c].empty())
      printf("camera %d: %zu pairs, median %.2f px\n", cameraNames[c], errorOfCamera[c].size(), median(errorOfCamera[c]));
  const char* bandName[3] = {"inner third", "middle third", "outer third"};
  for (int b = 0; b < 3; b++)
    if (!band[b].empty())
      printf("from the photo centre, %s of the half diagonal: %zu pairs, median %.2f px\n",
             bandName[b], band[b].size(), median(band[b]));
  printf("signed median: u - x %+.2f px, v - y %+.2f px\n", median(du), median(dv));
  const float overall = median(errors);
  printf("overall median: %.2f px; limit %.1f px (judged at frame 150): %s\n", overall, limitPixels,
         overall <= limitPixels ? "within" : "over");
  return 0;
}
