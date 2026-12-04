#ifndef POINTWALK_GSPLAT_LENS_H
#define POINTWALK_GSPLAT_LENS_H

// Step 11 (gsplat experiment): lens distortion. Moved here unchanged from
// production on 2026-12-04 (it was in generic/geometry.h, adapters/waymo_adapter.h
// and adapters/waymo_frame.h). Written by Claude. Compile with -I<repo>/production.

#include <cstdio>
#include <vector>
#include "generic/cpu_and_gpu.h"     // HD
#include "generic/geometry.h"        // CameraModel
#include "adapters/waymo_frame.h"    // readWaymoCameraCalibration, WaymoCameraCalibration

// A camera's lens distortion, OpenCV's radial-tangential model:
// radial k1, k2, k3; tangential p1, p2.
struct LensDistortion {
  float k1, k2, p1, p2, k3;
};

// A pinhole pixel (what cameraToPixel gives) -> where the real lens puts it.
// In:  u, v: pinhole pixel; the camera (fx, fy, cx, cy) and its lens.
// Out: ud, vd: the distorted pixel. With x = (u - cx) / fx, y = (v - cy) / fy,
//      r2 = x^2 + y^2, radial = 1 + k1 r2 + k2 r2^2 + k3 r2^3:
//        xd = x radial + 2 p1 x y + p2 (r2 + 2 x^2)
//        yd = y radial + p1 (r2 + 2 y^2) + 2 p2 x y
//      ud = fx xd + cx, vd = fy yd + cy.
HD inline void distortPixel(float u, float v, const CameraModel& camera, const LensDistortion& lens,
                            float& ud, float& vd)
{
  const float x = (u - camera.cx) / camera.fx;
  const float y = (v - camera.cy) / camera.fy;
  const float r2 = x * x + y * y;
  const float radial = 1.0f + r2 * (lens.k1 + r2 * (lens.k2 + r2 * lens.k3));
  const float xd = x * radial + 2.0f * lens.p1 * x * y + lens.p2 * (r2 + 2.0f * x * x);
  const float yd = y * radial + lens.p1 * (r2 + 2.0f * y * y) + 2.0f * lens.p2 * x * y;
  ud = camera.fx * xd + camera.cx;
  vd = camera.fy * yd + camera.cy;
}

// One camera's lens distortion. Waymo's k1 k2 p1 p2 k3 act on the
// pinhole coordinates (-yW / xW, -zW / xW), which are (x / z, y / z) in the
// Pointwalk camera frame, so they are copied unchanged.
inline void waymoLensDistortion(const WaymoCameraCalibration& cal, LensDistortion& lens)
{
  lens.k1 = static_cast<float>(cal.k1);
  lens.k2 = static_cast<float>(cal.k2);
  lens.p1 = static_cast<float>(cal.p1);
  lens.p2 = static_cast<float>(cal.p2);
  lens.k3 = static_cast<float>(cal.k3);
}

// Each camera's lens distortion, in the order of cameraNames (from loadWaymoCameras).
// Out: lenses[k] for cameraNames[k]; false, with a message, on any problem.
inline bool loadWaymoLensDistortions(const char* folder, const std::vector<int>& cameraNames,
                                     std::vector<LensDistortion>& lenses) {
  char path[1024];
  snprintf(path, sizeof path, "%s/camera_calibration.bin", folder);
  std::vector<WaymoCameraCalibration> raw;
  if (!readWaymoCameraCalibration(path, raw)) return false;
  std::vector<LensDistortion> out;
  for (int name : cameraNames) {
    const WaymoCameraCalibration* found = nullptr;
    for (const WaymoCameraCalibration& c : raw)
      if (c.camera == name) found = &c;
    if (!found) {
      fprintf(stderr, "%s: no camera %d\n", path, name);
      return false;
    }
    LensDistortion lens;
    waymoLensDistortion(*found, lens);
    out.push_back(lens);
  }
  lenses.swap(out);
  return true;
}

#endif
