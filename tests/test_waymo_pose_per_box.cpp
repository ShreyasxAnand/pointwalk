// CPU test: waymoVehicleToWorldPerBox (production/adapters/waymo_adapter.h).
// One box's Waymo pose (roll, pitch, yaw, x, y, z; vehicle -> world, Waymo
// axes) -> a Transform in Pointwalk axes, re-centred on an origin.
// Run with ./tests/run.sh, or alone:
//   g++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off -Isrc tests/test_waymo_pose_per_box.cpp -o build/test_waymo_pose_per_box
//   ./build/test_waymo_pose_per_box

#include <cmath>
#include <cstdio>
#include "../production/adapters/waymo_adapter.h"   // waymoVehicleToWorldPerBox, Transform, applyTransform

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

// Filled with 7s before each call, so an output the function never writes shows.
Transform garbage() {
  Transform T;
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) T.R[i][j] = 7.0f;
    T.t[i] = 7.0f;
  }
  return T;
}

// a = b * c for 3x3 doubles.
void multiply(const double b[3][3], const double c[3][3], double a[3][3]) {
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      a[i][j] = b[i][0] * c[0][j] + b[i][1] * c[1][j] + b[i][2] * c[2][j];
}

int main() {
  const double pi = 3.14159265358979323846;
  char name[240];

  // ---- a. yaw 90 deg (a left turn about Waymo's up), at the origin ----
  {
    const double origin[3] = {860.0, 15568.0, -651.0};
    const float pose[6] = {0.0f, 0.0f, static_cast<float>(pi / 2), 860.0f, 15568.0f, -651.0f};
    Transform T = garbage();
    waymoVehicleToWorldPerBox(pose, origin, T);
    float x, y, z;
    applyTransform(0.0f, 0.0f, 1.0f, T, x, y, z);   // 1 m ahead, Pointwalk axes
    const float off = fmaxf(fabsf(x + 1.0f), fmaxf(fabsf(y), fabsf(z)));
    printf("      yaw 90: dot (0, 0, 1) -> (%g, %g, %g)\n", x, y, z);
    snprintf(name, sizeof name, "a. yaw 90 deg sends a dot 1 m ahead to (-1, 0, 0) within 1e-6 (off by %g)", off);
    report(name, off < 1e-6f);
  }

  // ---- b. a position near 15,000 m, origin 2 m behind it along Waymo x ----
  {
    const double origin[3] = {14998.0, 860.0, -651.0};
    const float pose[6] = {0.0f, 0.0f, 0.0f, 15000.0f, 860.0f, -651.0f};
    Transform T = garbage();
    waymoVehicleToWorldPerBox(pose, origin, T);
    const float off = fmaxf(fabsf(T.t[0]), fmaxf(fabsf(T.t[1]), fabsf(T.t[2] - 2.0f)));
    printf("      far away: t = (%g, %g, %g)\n", T.t[0], T.t[1], T.t[2]);
    snprintf(name, sizeof name, "b. position 15000 m, origin 2 m behind: t is (0, 0, 2) within 1e-3 (off by %g)", off);
    report(name, off < 1e-3f);
  }

  // ---- c. roll, pitch and yaw all non-zero: catches a wrong rotation order ----
  {
    const float roll = 0.3f, pitch = -0.2f, yaw = 1.1f;
    const double origin[3] = {866.0, 15563.5, -651.5};
    const double shift[3] = {1.5, -2.0, 0.25};   // Waymo world axes, from the origin
    const float pose[6] = {roll, pitch, yaw, 867.5f, 15561.5f, -651.25f};

    // Expected, in doubles: Waymo R = Rz(yaw) * Ry(pitch) * Rx(roll); then the
    // axis change A (Pointwalk x = -Waymo y, y = -Waymo z, z = Waymo x):
    // R' = A R A^T, t' = A t.
    const double cr = cos((double)roll), sr = sin((double)roll);
    const double cp = cos((double)pitch), sp = sin((double)pitch);
    const double cy = cos((double)yaw), sy = sin((double)yaw);
    const double Rx[3][3] = {{1, 0, 0}, {0, cr, -sr}, {0, sr, cr}};
    const double Ry[3][3] = {{cp, 0, sp}, {0, 1, 0}, {-sp, 0, cp}};
    const double Rz[3][3] = {{cy, -sy, 0}, {sy, cy, 0}, {0, 0, 1}};
    const double A[3][3] = {{0, -1, 0}, {0, 0, -1}, {1, 0, 0}};
    const double At[3][3] = {{0, 0, 1}, {-1, 0, 0}, {0, -1, 0}};
    double yp[3][3], R[3][3], AR[3][3], expectedR[3][3], wrongYp[3][3], wrong[3][3], Awrong[3][3], wrongR[3][3];
    multiply(Ry, Rx, yp);
    multiply(Rz, yp, R);
    multiply(A, R, AR);
    multiply(AR, At, expectedR);
    multiply(Ry, Rz, wrongYp);          // the other order: Rx * Ry * Rz
    multiply(Rx, wrongYp, wrong);
    multiply(A, wrong, Awrong);
    multiply(Awrong, At, wrongR);
    double expectedT[3];
    for (int i = 0; i < 3; i++) expectedT[i] = A[i][0] * shift[0] + A[i][1] * shift[1] + A[i][2] * shift[2];

    Transform T = garbage();
    waymoVehicleToWorldPerBox(pose, origin, T);
    double offR = 0.0, offT = 0.0, wrongGap = 0.0;
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        offR = fmax(offR, fabs(T.R[i][j] - expectedR[i][j]));
        wrongGap = fmax(wrongGap, fabs(wrongR[i][j] - expectedR[i][j]));
      }
      offT = fmax(offT, fabs(T.t[i] - expectedT[i]));
    }
    printf("      expected R row 0 (%.6f, %.6f, %.6f), got (%g, %g, %g)\n",
           expectedR[0][0], expectedR[0][1], expectedR[0][2], T.R[0][0], T.R[0][1], T.R[0][2]);
    printf("      expected t (%.6f, %.6f, %.6f), got (%g, %g, %g)\n",
           expectedT[0], expectedT[1], expectedT[2], T.t[0], T.t[1], T.t[2]);
    printf("      (the order Rx * Ry * Rz would be off by %.3f, so this case tells them apart)\n", wrongGap);
    snprintf(name, sizeof name, "c. roll 0.3, pitch -0.2, yaw 1.1: R = Rz Ry Rx in Pointwalk axes within 1e-6 (off by %g)", offR);
    report(name, offR < 1e-6);
    snprintf(name, sizeof name, "d. same box: t = (2, -0.25, 1.5) within 1e-4 (off by %g)", offT);
    report(name, offT < 1e-4);
  }

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
