// CPU test: waymoEgoCamera: one camera's calibration -> its lens scaled to a picture width, and
// box -> camera for the ego box of waymoEgoShape.

#include <cmath>
#include <cstdio>
#include "../adapters/waymo_adapter.h"   // waymoEgoCamera

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

bool near(float a, float b, float tolerance = 1e-4f) { return fabsf(a - b) < tolerance; }

int main() {
  // A front camera looking straight ahead (camera frame = vehicle axes in Waymo), mounted at
  // Waymo (1.539, -0.024, 2.115): 1.539 m ahead, 0.024 m right, 2.115 m up.
  WaymoCameraCalibration cal = WaymoCameraCalibration();
  cal.camera = 1;
  cal.width = 1920;
  cal.height = 1280;
  cal.f_u = cal.f_v = 2055.6;
  cal.c_u = 939.7;
  cal.c_v = 641.1;
  for (int i = 0; i < 4; i++) cal.extrinsic[5 * i] = 1.0;
  cal.extrinsic[3] = 1.539;
  cal.extrinsic[7] = -0.024;
  cal.extrinsic[11] = 2.115;

  CameraModel lens;
  Transform boxToCamera;
  waymoEgoCamera(cal, 640, lens, boxToCamera);

  report("a1. 640 wide, 427 high (1280 / 3, rounded)", lens.width == 640 && lens.height == 427);
  report("a2. fx = fy = 2055.6 / 3", near(lens.fx, 685.2f) && near(lens.fy, 685.2f));
  report("a3. cx, cy: pixel centres scaled, (c + 0.5) / 3 - 0.5",
         near(lens.cx, (939.7f + 0.5f) / 3.0f - 0.5f) && near(lens.cy, (641.1f + 0.5f) / 3.0f - 0.5f));

  // The ego box centre is Waymo (1.46, 0, 0.9): the camera is at (0.024, -1.215, 0.079) in the box frame.
  float x, y, z;
  applyTransform(0.024f, -1.215f, 0.079f, boxToCamera, x, y, z);
  report("b1. the camera's place in the box goes to the camera origin", near(x, 0.0f) && near(y, 0.0f) && near(z, 0.0f));
  applyTransform(0.024f, -1.215f, 10.079f, boxToCamera, x, y, z);
  report("b2. 10 m ahead of the camera in the box is 10 m along the camera's z", near(x, 0.0f) && near(y, 0.0f) && near(z, 10.0f));
  applyTransform(1.024f, -1.215f, 0.079f, boxToCamera, x, y, z);
  report("b3. 1 m to the right in the box is the camera's +x", near(x, 1.0f) && near(y, 0.0f) && near(z, 0.0f));

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
