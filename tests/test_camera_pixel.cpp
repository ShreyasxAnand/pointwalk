// CPU test: cameraToPixel (production/generic/geometry.h).
// A dot in the camera frame (x right, y down, z forward) -> (u, v) in the photo.
// Run with ./tests/run.sh, or alone:
//   g++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off -Isrc tests/test_camera_pixel.cpp -o build/test_camera_pixel
//   ./build/test_camera_pixel

#include <cmath>
#include <cstdio>
#include "../production/generic/geometry.h"   // CameraModel, cameraToPixel, cameraMinDepth

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

CameraModel makeCamera(float fx, float fy, float cx, float cy) {
  return CameraModel{1920, 1280, fx, fy, cx, cy, Transform{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {0, 0, 0}}};
}

// Runs cameraToPixel and checks: returns true, and (u, v) within 1e-3 of the expected.
void expectPixel(const char* what, float x, float y, float z, const CameraModel& camera, float eu, float ev) {
  float u = -7777.0f, v = -7777.0f;
  const bool front = cameraToPixel(x, y, z, camera, u, v);
  char name[240];
  snprintf(name, sizeof name, "%s -> (%g, %g) (got %s, (%g, %g))", what, eu, ev, front ? "true" : "false", u, v);
  report(name, front && fabsf(u - eu) < 1e-3f && fabsf(v - ev) < 1e-3f);
}

// Runs cameraToPixel and checks it returns false.
void expectBehind(const char* what, float x, float y, float z, const CameraModel& camera) {
  float u = 0.0f, v = 0.0f;
  char name[240];
  snprintf(name, sizeof name, "%s -> false", what);
  report(name, !cameraToPixel(x, y, z, camera, u, v));
}

int main() {
  const CameraModel cam = makeCamera(1000.0f, 1000.0f, 960.0f, 640.0f);

  // ---- 1-3. in front ----
  expectPixel("1. on the looking direction (0, 0, 10): lands on (cx, cy)", 0.0f, 0.0f, 10.0f, cam, 960.0f, 640.0f);
  expectPixel("2. (1, 0.5, 10): right and down of centre", 1.0f, 0.5f, 10.0f, cam, 1060.0f, 690.0f);
  expectPixel("3. (2, 1, 20): twice as far, same direction, same pixel", 2.0f, 1.0f, 20.0f, cam, 1060.0f, 690.0f);
  expectPixel("4. (-3, -2, 10): left and up of centre", -3.0f, -2.0f, 10.0f, cam, 660.0f, 440.0f);

  // ---- 5-6. fx and fy, cx and cy each used where they belong ----
  const CameraModel tall = makeCamera(1000.0f, 2000.0f, 960.0f, 640.0f);
  expectPixel("5. fx 1000, fy 2000, (1, 1, 10): fy scales v only", 1.0f, 1.0f, 10.0f, tall, 1060.0f, 840.0f);
  const CameraModel corner = makeCamera(1000.0f, 1000.0f, 0.0f, 0.0f);
  expectPixel("6. cx = cy = 0, (-2, -1, 10): off the photo is still true", -2.0f, -1.0f, 10.0f, corner, -200.0f, -100.0f);

  // ---- 7-10. not in front ----
  expectBehind("7. behind the camera (1, 0.5, -10)", 1.0f, 0.5f, -10.0f, cam);
  expectBehind("8. in the camera's own plane, z = 0 (no divide by zero)", 1.0f, 0.5f, 0.0f, cam);
  expectBehind("9. z exactly cameraMinDepth (0, 0, 0.1)", 0.0f, 0.0f, cameraMinDepth, cam);
  expectPixel("10. z = 0.2, just past cameraMinDepth: (0.01, 0, 0.2)", 0.01f, 0.0f, 0.2f, cam, 1010.0f, 640.0f);
  report("11. cameraMinDepth is 0.1 m", cameraMinDepth == 0.1f);

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
