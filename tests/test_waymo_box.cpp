// CPU test: waymoBoxToObjectBox (production/adapters/waymo_adapter.h).
// One Waymo box (centre, size, heading; Waymo vehicle axes: x forward, y left,
// z up) -> an ObjectBox (Pointwalk axes: x right, y down, z forward).
// Run with ./tests/run.sh, or alone:
//   g++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off -Isrc tests/test_waymo_box.cpp -o build/test_waymo_box
//   ./build/test_waymo_box

#include <cmath>
#include <cstdio>
#include "../production/adapters/waymo_adapter.h"   // waymoBoxToObjectBox, WaymoBox, ObjectBox, applyTransform

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

// Filled with 7s before each call, so a field the function never writes shows.
ObjectBox garbage() {
  ObjectBox b;
  b.object = 7777;
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) b.vehicleToBox.R[i][j] = 7.0f;
    b.vehicleToBox.t[i] = 7.0f;
    b.halfSize[i] = 7.0f;
  }
  return b;
}

WaymoBox waymoBox(double cx, double cy, double cz, double sx, double sy, double sz, double heading) {
  WaymoBox w;
  w.timestamp = 0;
  w.frame = 0;
  w.objectId = "test";
  w.center[0] = cx; w.center[1] = cy; w.center[2] = cz;
  w.size[0] = sx;   w.size[1] = sy;   w.size[2] = sz;
  w.heading = heading;
  w.type = 1;
  w.numLidarPoints = 0;
  w.numTopLidarPoints = 0;
  return w;
}

// A Waymo vehicle-frame dot -> Pointwalk vehicle frame -> the box frame.
// Returns the largest distance from the expected box-frame dot.
float offBy(const ObjectBox& b, double wx, double wy, double wz, float ex, float ey, float ez,
            float out[3]) {
  // Pointwalk x = -Waymo y, y = -Waymo z, z = Waymo x (the adapter's mapping).
  applyTransform(static_cast<float>(-wy), static_cast<float>(-wz), static_cast<float>(wx),
                 b.vehicleToBox, out[0], out[1], out[2]);
  return fmaxf(fabsf(out[0] - ex), fmaxf(fabsf(out[1] - ey), fabsf(out[2] - ez)));
}

int main() {
  const double pi = 3.14159265358979323846;
  char name[240];
  float p[3];

  // ---- a. heading 0: a car 4 m long, 2 m wide, 1.5 m tall at Waymo (10, 2, 1) ----
  {
    ObjectBox b = garbage();
    waymoBoxToObjectBox(waymoBox(10, 2, 1, 4, 2, 1.5, 0.0), 3, b);
    report("a1. object number is passed through (3)", b.object == 3);
    snprintf(name, sizeof name, "a2. half sizes: width 1, height 0.75, length 2 (got %g, %g, %g)",
             b.halfSize[0], b.halfSize[1], b.halfSize[2]);
    report(name, b.halfSize[0] == 1.0f && b.halfSize[1] == 0.75f && b.halfSize[2] == 2.0f);

    struct { const char* what; double wx, wy, wz; float ex, ey, ez; } cases[] = {
      {"a3. the centre, Waymo (10, 2, 1) -> box (0, 0, 0)",                  10, 2, 1,     0, 0, 0},
      {"a4. front face, Waymo (12, 2, 1) -> box (0, 0, 2) (z = object forward)", 12, 2, 1,  0, 0, 2},
      {"a5. 1 m to the object's left, Waymo (10, 3, 1) -> box (-1, 0, 0)",   10, 3, 1,    -1, 0, 0},
      {"a6. top, Waymo (10, 2, 1.75) -> box (0, -0.75, 0) (y down)",         10, 2, 1.75,  0, -0.75f, 0},
    };
    for (const auto& c : cases) {
      const float off = offBy(b, c.wx, c.wy, c.wz, c.ex, c.ey, c.ez, p);
      printf("      -> box (%g, %g, %g)\n", p[0], p[1], p[2]);
      snprintf(name, sizeof name, "%s within 1e-6 (off by %g)", c.what, off);
      report(name, off < 1e-6f);
    }
  }

  // ---- b. heading 90 deg: the car faces Waymo +y (left of our vehicle) ----
  {
    ObjectBox b = garbage();
    waymoBoxToObjectBox(waymoBox(10, 2, 1, 4, 2, 1.5, pi / 2), 0, b);
    struct { const char* what; double wx, wy, wz; float ex, ey, ez; } cases[] = {
      {"b1. 2 m along its heading, Waymo (10, 4, 1) -> box (0, 0, 2)",        10, 4, 1, 0, 0, 2},
      {"b2. 1 m vehicle-forward is the car's right, Waymo (11, 2, 1) -> box (1, 0, 0)", 11, 2, 1, 1, 0, 0},
    };
    for (const auto& c : cases) {
      const float off = offBy(b, c.wx, c.wy, c.wz, c.ex, c.ey, c.ez, p);
      printf("      -> box (%g, %g, %g)\n", p[0], p[1], p[2]);
      snprintf(name, sizeof name, "%s within 1e-6 (off by %g)", c.what, off);
      report(name, off < 1e-6f);
    }
  }

  // ---- c. R equals the written-out matrix: vehicleToBox.R = [[c,0,s],[0,1,0],[-s,0,c]] ----
  {
    const double h = 0.3;
    ObjectBox b = garbage();
    waymoBoxToObjectBox(waymoBox(-5, 7, 0.5, 4, 2, 1.5, h), 0, b);
    const double c = cos(h), s = sin(h);
    const double expected[3][3] = {{c, 0, s}, {0, 1, 0}, {-s, 0, c}};
    double off = 0;
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) off = fmax(off, fabs(b.vehicleToBox.R[i][j] - expected[i][j]));
    snprintf(name, sizeof name, "c. heading 0.3: vehicleToBox.R = [[c,0,s],[0,1,0],[-s,0,c]] within 1e-7 (off by %g)", off);
    report(name, off < 1e-7);
  }

  // ---- d. any heading: a box-frame dot placed by the written-out formula comes back ----
  {
    const double h = -2.5;
    const double cx = 23.5, cy = -8.25, cz = 1.1;   // Waymo axes
    ObjectBox b = garbage();
    waymoBoxToObjectBox(waymoBox(cx, cy, cz, 4.4, 1.9, 1.6, h), 0, b);
    // Box-frame dot (right 0.7, down 0.3, forward 1.8) -> Waymo vehicle frame, in doubles:
    // forward along (cos h, sin h, 0), right along (sin h, -cos h, 0), down along (0, 0, -1).
    const double right = 0.7, down = 0.3, forward = 1.8;
    const double wx = cx + forward * cos(h) + right * sin(h);
    const double wy = cy + forward * sin(h) - right * cos(h);
    const double wz = cz - down;
    const float off = offBy(b, wx, wy, wz, 0.7f, 0.3f, 1.8f, p);
    printf("      -> box (%g, %g, %g)\n", p[0], p[1], p[2]);
    snprintf(name, sizeof name, "d. heading -2.5: box dot (0.7, 0.3, 1.8) comes back within 1e-5 (off by %g)", off);
    report(name, off < 1e-5f);
  }

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
