// CPU test: waymoCameraModel (production/adapters/waymo_adapter.h).
// One Waymo camera calibration (extrinsic: camera -> vehicle, Waymo axes on
// both sides; camera x = looking direction, y left, z up) -> a CameraModel
// (Pointwalk axes: x right, y down, z = looking direction).
// Run with ./tests/run.sh, or alone:
//   g++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off -Isrc tests/test_waymo_camera.cpp -o build/test_waymo_camera
//   ./build/test_waymo_camera

#include <cmath>
#include <cstdio>
#include "../production/adapters/waymo_adapter.h"   // waymoCameraModel, WaymoCameraCalibration, CameraModel

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

// A calibration whose extrinsic rotation is given row by row, shift (1.5, 0, 2).
WaymoCameraCalibration calibration(const double R[3][3]) {
  WaymoCameraCalibration c;
  c.camera = 1;
  c.width = 1920;
  c.height = 1280;
  c.shutterDirection = 2;
  c.f_u = 2000.0; c.f_v = 2010.0; c.c_u = 960.5; c.c_v = 640.25;
  c.k1 = 0.04; c.k2 = -0.33; c.p1 = 0.001; c.p2 = -0.001; c.k3 = 0.0;   // ignored in version 1
  const double t[3] = {1.5, 0.0, 2.0};
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) c.extrinsic[4 * i + j] = R[i][j];
    c.extrinsic[4 * i + 3] = t[i];
  }
  c.extrinsic[12] = 0; c.extrinsic[13] = 0; c.extrinsic[14] = 0; c.extrinsic[15] = 1;
  return c;
}

// Filled with 7s before each call, so a field the function never writes shows.
CameraModel garbage() {
  CameraModel m;
  m.width = m.height = 7777;
  m.fx = m.fy = m.cx = m.cy = 7.0f;
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) m.vehicleToCamera.R[i][j] = 7.0f;
    m.vehicleToCamera.t[i] = 7.0f;
  }
  return m;
}

// A Waymo vehicle-frame dot -> Pointwalk vehicle frame -> the camera frame.
// Returns the largest distance from the expected camera-frame dot.
float offBy(const CameraModel& m, double wx, double wy, double wz, float ex, float ey, float ez, float out[3]) {
  applyTransform(static_cast<float>(-wy), static_cast<float>(-wz), static_cast<float>(wx),
                 m.vehicleToCamera, out[0], out[1], out[2]);
  return fmaxf(fabsf(out[0] - ex), fmaxf(fabsf(out[1] - ey), fabsf(out[2] - ez)));
}

int main() {
  char name[240];
  float p[3];

  // ---- a. a front camera at Waymo (1.5, 0, 2), not turned ----
  {
    const double straight[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    CameraModel m = garbage();
    waymoCameraModel(calibration(straight), m);
    report("a1. width 1920, height 1280 copied", m.width == 1920 && m.height == 1280);
    snprintf(name, sizeof name, "a2. fx = f_u 2000, fy = f_v 2010, cx = c_u 960.5, cy = c_v 640.25 (got %g, %g, %g, %g)",
             m.fx, m.fy, m.cx, m.cy);
    report(name, m.fx == 2000.0f && m.fy == 2010.0f && m.cx == 960.5f && m.cy == 640.25f);

    struct { const char* what; double wx, wy, wz; float ex, ey, ez; } cases[] = {
      {"a3. 10 m ahead of the camera, Waymo (11.5, 0, 2) -> camera (0, 0, 10)", 11.5, 0, 2, 0, 0, 10},
      {"a4. 1 m to the left, Waymo (11.5, 1, 2) -> camera (-1, 0, 10)",        11.5, 1, 2, -1, 0, 10},
      {"a5. 1 m up, Waymo (11.5, 0, 3) -> camera (0, -1, 10)",                 11.5, 0, 3, 0, -1, 10},
      {"a6. the camera itself, Waymo (1.5, 0, 2) -> camera (0, 0, 0)",          1.5, 0, 2, 0, 0, 0},
    };
    for (const auto& c : cases) {
      const float off = offBy(m, c.wx, c.wy, c.wz, c.ex, c.ey, c.ez, p);
      printf("      -> camera (%g, %g, %g)\n", p[0], p[1], p[2]);
      snprintf(name, sizeof name, "%s within 1e-6 (off by %g)", c.what, off);
      report(name, off < 1e-6f);
    }
  }

  // ---- b. a camera turned 90 deg left (looks along Waymo +y), same place ----
  // Extrinsic columns = the camera's axes in the vehicle frame:
  // camera x (looking) -> (0, 1, 0), camera y (its left) -> (-1, 0, 0), z (up) -> (0, 0, 1).
  {
    const double left[3][3] = {{0, -1, 0}, {1, 0, 0}, {0, 0, 1}};
    CameraModel m = garbage();
    waymoCameraModel(calibration(left), m);
    struct { const char* what; double wx, wy, wz; float ex, ey, ez; } cases[] = {
      {"b1. 10 m to the vehicle's left, Waymo (1.5, 10, 2) -> camera (0, 0, 10)", 1.5, 10, 2, 0, 0, 10},
      // Looking left, the camera's right is the vehicle's forward (its left, camera y, is (-1, 0, 0)).
      {"b2. 1 m further forward is the camera's right, Waymo (2.5, 10, 2) -> camera (1, 0, 10)", 2.5, 10, 2, 1, 0, 10},
    };
    for (const auto& c : cases) {
      const float off = offBy(m, c.wx, c.wy, c.wz, c.ex, c.ey, c.ez, p);
      printf("      -> camera (%g, %g, %g)\n", p[0], p[1], p[2]);
      snprintf(name, sizeof name, "%s within 1e-6 (off by %g)", c.what, off);
      report(name, off < 1e-6f);
    }
  }

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
