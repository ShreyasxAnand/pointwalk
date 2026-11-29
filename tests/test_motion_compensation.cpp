// CPU test: motion compensation and the photo's own pose (production/adapters/waymo_adapter.h).
//   waymoCaptureToFrameVehicle(framePose, boxPose, T): a dot measured when the
//     vehicle was at boxPose (per-box lidar_pose) -> the vehicle frame at the
//     frame instant (framePose). T = inverse(frame vehicleToWorld) * box
//     vehicleToWorld, in doubles, Pointwalk axes on both sides.
//   waymoFrameVehicleToCamera(framePose, photoVehicleToWorld, extrinsic, T):
//     vehicle at the frame instant -> camera, the photo taken from photo pose:
//     T = inverse(extrinsic) * inverse(photo pose) * frame pose, in doubles.
// Written before the code (motion compensation, 2026-11-29).
// Run with ./tests/run.sh, or alone:
//   g++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off -Isrc tests/test_motion_compensation.cpp -o build/test_motion_compensation
//   ./build/test_motion_compensation

#include <cmath>
#include <cstdio>
#include "../production/adapters/waymo_adapter.h"   // the two functions, Transform, applyTransform,
                                                    // waymoMatrixToTransform, invertTransform

int failures = 0;

void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

Transform garbage() {
  Transform T;
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) T.R[i][j] = 7.0f;
    T.t[i] = 7.0f;
  }
  return T;
}

// A Waymo 4x4 (row by row) from roll, pitch, yaw and a position, R = Rz Ry Rx,
// the same convention as lidar_pose. Angles are taken as floats first, as the box pose stores them.
void poseMatrix(float roll, float pitch, float yaw, double x, double y, double z, double M[16]) {
  const double cr = cos(roll), sr = sin(roll), cp = cos(pitch), sp = sin(pitch), cy = cos(yaw), sy = sin(yaw);
  const double R[9] = {cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
                       sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
                       -sp,     cp * sr,                cp * cr};
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) M[4 * i + j] = R[3 * i + j];
  }
  M[3] = x; M[7] = y; M[11] = z;
  M[12] = 0; M[13] = 0; M[14] = 0; M[15] = 1;
}

WaymoPose framePoseOf(const double M[16]) {
  WaymoPose p;
  p.timestamp = 0;
  for (int i = 0; i < 16; i++) p.vehicleToWorld[i] = M[i];
  return p;
}

float maxOff(float x, float y, float z, float ex, float ey, float ez) {
  return fmaxf(fabsf(x - ex), fmaxf(fabsf(y - ey), fabsf(z - ez)));
}

int main() {
  const double pi = 3.14159265358979323846;
  char name[260];

  // ---- a. the box pose is the frame pose: nothing moves ----
  {
    double F[16];
    poseMatrix(0.01f, -0.02f, 0.3f, 15000.0, 860.0, -651.0, F);
    const float box[6] = {0.01f, -0.02f, 0.3f, 15000.0f, 860.0f, -651.0f};
    Transform T = garbage();
    waymoCaptureToFrameVehicle(framePoseOf(F), box, T);
    float x, y, z;
    applyTransform(3.0f, -1.0f, 20.0f, T, x, y, z);
    const float off = maxOff(x, y, z, 3.0f, -1.0f, 20.0f);
    snprintf(name, sizeof name, "a. same pose: dot (3, -1, 20) stays within 1e-5 m (off by %g)", off);
    report(name, off < 1e-5f);
  }

  // ---- b. the vehicle was 0.25 m further forward when the box was measured ----
  {
    double F[16];
    poseMatrix(0.0f, 0.0f, 0.0f, 15000.0, 860.0, -651.0, F);
    const float box[6] = {0.0f, 0.0f, 0.0f, 15000.25f, 860.0f, -651.0f};   // +0.25 along Waymo x (forward, yaw 0)
    Transform T = garbage();
    waymoCaptureToFrameVehicle(framePoseOf(F), box, T);
    float x, y, z;
    applyTransform(0.0f, 0.0f, 10.0f, T, x, y, z);   // 10 m ahead at capture
    const float off = maxOff(x, y, z, 0.0f, 0.0f, 10.25f);
    printf("      0.25 m forward: dot (0, 0, 10) -> (%g, %g, %g)\n", x, y, z);
    snprintf(name, sizeof name, "b. vehicle 0.25 m ahead at capture: the dot is 10.25 m ahead at the frame instant "
             "(off by %g)", off);
    report(name, off < 1e-5f);
  }

  // ---- c. the vehicle had turned 90 deg left when the box was measured ----
  {
    double F[16];
    poseMatrix(0.0f, 0.0f, 0.0f, 860.0, 15568.0, -651.0, F);
    const float box[6] = {0.0f, 0.0f, static_cast<float>(pi / 2), 860.0f, 15568.0f, -651.0f};
    Transform T = garbage();
    waymoCaptureToFrameVehicle(framePoseOf(F), box, T);
    float x, y, z;
    applyTransform(0.0f, 0.0f, 1.0f, T, x, y, z);   // 1 m ahead at capture = 1 m to the left now
    const float off = maxOff(x, y, z, -1.0f, 0.0f, 0.0f);
    snprintf(name, sizeof name, "c. turned 90 deg left at capture: (0, 0, 1) -> (-1, 0, 0) within 1e-6 (off by %g)", off);
    report(name, off < 1e-6f);
  }

  // ---- d. near 15,000 m, yaw 0.7, moved 0.0078125 m along world x: no float cancellation ----
  {
    double F[16];
    poseMatrix(0.0f, 0.0f, 0.7f, 15000.0, 860.0, -651.0, F);
    const float box[6] = {0.0f, 0.0f, 0.7f, 15000.0078125f, 860.0f, -651.0f};   // exact in float
    Transform T = garbage();
    waymoCaptureToFrameVehicle(framePoseOf(F), box, T);
    // Expected: the dot moves by R^T (0.0078125, 0, 0) in Waymo vehicle axes, then to Pointwalk axes.
    const double d = 0.0078125, c = cos(0.7f), s = sin(0.7f);
    const double wx = c * d, wy = -s * d;                    // R^T * (d, 0, 0), Waymo vehicle axes
    float x, y, z;
    applyTransform(0.0f, 0.0f, 0.0f, T, x, y, z);
    const float off = maxOff(x, y, z, static_cast<float>(-wy), 0.0f, static_cast<float>(wx));
    printf("      7.8 mm at 15 km: dot (0, 0, 0) -> (%.7f, %.7f, %.7f), expected (%.7f, 0, %.7f)\n",
           x, y, z, -wy, wx);
    snprintf(name, sizeof name, "d. 7.8 mm offset at 15,000 m comes out within 1e-6 m (off by %g)", off);
    report(name, off < 1e-6f);
  }

  // ---- e. a box with no return (six zeros): identity ----
  {
    double F[16];
    poseMatrix(0.0f, 0.0f, 1.0f, 15000.0, 860.0, -651.0, F);
    const float box[6] = {0, 0, 0, 0, 0, 0};
    Transform T = garbage();
    waymoCaptureToFrameVehicle(framePoseOf(F), box, T);
    bool identity = true;
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) identity = identity && T.R[i][j] == (i == j ? 1.0f : 0.0f);
      identity = identity && T.t[i] == 0.0f;
    }
    report("e. no return (six zeros): identity, exactly", identity);
  }

  // Camera: Waymo extrinsic camera -> vehicle, camera 1.5 m forward and 2 m up, looking forward.
  double E[16];
  poseMatrix(0.0f, 0.0f, 0.0f, 1.5, 0.0, 2.0, E);

  // ---- f. the photo taken from the frame pose: the mount alone ----
  {
    double F[16];
    poseMatrix(0.0f, 0.0f, 0.4f, 15000.0, 860.0, -651.0, F);
    Transform T = garbage(), cameraToVehicle, mountOnly;
    waymoFrameVehicleToCamera(framePoseOf(F), F, E, T);
    waymoMatrixToTransform(E, cameraToVehicle);
    invertTransform(cameraToVehicle, mountOnly);
    float x, y, z, ex, ey, ez;
    applyTransform(2.0f, 1.0f, 30.0f, T, x, y, z);
    applyTransform(2.0f, 1.0f, 30.0f, mountOnly, ex, ey, ez);
    const float off = maxOff(x, y, z, ex, ey, ez);
    snprintf(name, sizeof name, "f. photo pose = frame pose: same as the mount alone within 1e-5 (off by %g)", off);
    report(name, off < 1e-5f);
  }

  // ---- g. the photo taken after the vehicle moved 1 m forward ----
  {
    double F[16], P[16];
    poseMatrix(0.0f, 0.0f, 0.4f, 15000.0, 860.0, -651.0, F);
    poseMatrix(0.0f, 0.0f, 0.4f, 15000.0 + cos(0.4f), 860.0 + sin(0.4f), -651.0, P);   // 1 m along the heading
    Transform T = garbage();
    waymoFrameVehicleToCamera(framePoseOf(F), P, E, T);
    float x, y, z;
    applyTransform(0.0f, -2.0f, 10.0f, T, x, y, z);   // 10 m ahead of the vehicle at the frame instant, camera height
    // The camera is 1.5 m forward of the vehicle and the vehicle moved 1 m: the dot is 10 - 1.5 - 1 = 7.5 m ahead.
    const float off = maxOff(x, y, z, 0.0f, 0.0f, 7.5f);
    printf("      photo 1 m later: dot (0, -2, 10) -> camera (%g, %g, %g)\n", x, y, z);
    snprintf(name, sizeof name, "g. photo taken 1 m further on: the dot is 7.5 m ahead of the camera, not 8.5 (off by %g)", off);
    report(name, off < 1e-5f);
  }

  printf("%d check(s) failed\n", failures);
  return failures ? 1 : 0;
}
