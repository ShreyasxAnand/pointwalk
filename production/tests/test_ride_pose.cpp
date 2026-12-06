// CPU test: ridePose: the camera pose for riding in a box: the seat (box frame) taken to the world,
// yaw from the box's length axis; pitch is left as it was.

#include <cmath>
#include <cstdio>
#include "../generic/worldstate.h"   // ridePose

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

bool near(float a, float b) { return fabsf(a - b) < 1e-5f; }

// A box turned by yaw about the vertical (setPose's yaw: forward is (sin yaw, 0, cos yaw)), centre c.
Transform turnedBox(float yaw, float cx, float cy, float cz) {
  Transform t = Transform();
  t.R[0][0] = cosf(yaw);  t.R[0][2] = sinf(yaw);
  t.R[1][1] = 1.0f;
  t.R[2][0] = -sinf(yaw); t.R[2][2] = cosf(yaw);
  t.t[0] = cx; t.t[1] = cy; t.t[2] = cz;
  return t;
}

int main() {
  const float seat[3] = {-0.4f, -0.4f, 0.34f};   // left, up, forward of the box centre
  Pose pose = {9.0f, 9.0f, 9.0f, 9.0f, 0.25f};

  ridePose(turnedBox(0.0f, 10.0f, -0.9f, 20.0f), seat, pose);
  report("a1. box facing +z: seat at (9.6, -1.3, 20.34)", near(pose.x, 9.6f) && near(pose.y, -1.3f) && near(pose.z, 20.34f));
  report("a2. box facing +z: yaw 0", near(pose.yaw, 0.0f));
  report("a3. pitch is not touched", pose.pitch == 0.25f);

  const float half = 1.5707963f;
  ridePose(turnedBox(half, 0.0f, -0.9f, 0.0f), seat, pose);
  report("b1. box facing +x (yaw +90 deg): yaw +pi/2", near(pose.yaw, half));
  report("b2. box facing +x: forward 0.34 is +x, left 0.4 is +z", near(pose.x, 0.34f) && near(pose.z, 0.4f));

  ridePose(turnedBox(-2.5f, 0.0f, 0.0f, 0.0f), seat, pose);
  report("c1. box at yaw -2.5: yaw -2.5", near(pose.yaw, -2.5f));

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
