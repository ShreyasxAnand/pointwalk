// CPU test: insideObjectBox (production/generic/geometry.h).
// Boxes are built by hand here (no Waymo): vehicleToBox with an exact R, so
// every dot below lands on an exact box-frame coordinate.
// Run with ./tests/run.sh, or alone:
//   g++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off -Isrc tests/test_inside_object_box.cpp -o build/test_inside_object_box
//   ./build/test_inside_object_box

#include <cstdio>
#include "../production/generic/geometry.h"   // ObjectBox, insideObjectBox, objectBoxMargin, invertTransform

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

// A box whose axes are R's columns in the vehicle frame, centred at c.
ObjectBox makeBox(const float R[3][3], float cx, float cy, float cz,
                  float halfX, float halfY, float halfZ) {
  Transform boxToVehicle;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) boxToVehicle.R[i][j] = R[i][j];
  boxToVehicle.t[0] = cx;
  boxToVehicle.t[1] = cy;
  boxToVehicle.t[2] = cz;
  ObjectBox box;
  box.object = 0;
  invertTransform(boxToVehicle, box.vehicleToBox);
  box.halfSize[0] = halfX;
  box.halfSize[1] = halfY;
  box.halfSize[2] = halfZ;
  return box;
}

int main() {
  const float straight[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  // Turned 90 deg right: the object's forward (box z) points along vehicle +x.
  // Columns: box x -> (0, 0, -1), box y -> (0, 1, 0), box z -> (1, 0, 0).
  const float turned[3][3] = {{0, 0, 1}, {0, 1, 0}, {-1, 0, 0}};

  // A car 2 m wide, 1.5 m tall, 4 m long, 10 m ahead.
  const ObjectBox car = makeBox(straight, 0.0f, 0.0f, 10.0f, 1.0f, 0.75f, 2.0f);

  // ---- 1-3. centre, surface, just past the surface (margin 0) ----
  report("1. the centre (0, 0, 10) is inside", insideObjectBox(0.0f, 0.0f, 10.0f, car, 0.0f));
  report("2a. on the +x face (1, 0, 10) is inside", insideObjectBox(1.0f, 0.0f, 10.0f, car, 0.0f));
  report("2b. on the -y face (0, -0.75, 10) is inside", insideObjectBox(0.0f, -0.75f, 10.0f, car, 0.0f));
  report("2c. on the +z face (0, 0, 12) is inside", insideObjectBox(0.0f, 0.0f, 12.0f, car, 0.0f));
  report("2d. on the corner (-1, 0.75, 8) is inside", insideObjectBox(-1.0f, 0.75f, 8.0f, car, 0.0f));
  report("3a. 1 mm past +x (1.001, 0, 10) is outside", !insideObjectBox(1.001f, 0.0f, 10.0f, car, 0.0f));
  report("3b. 1 mm past -x (-1.001, 0, 10) is outside", !insideObjectBox(-1.001f, 0.0f, 10.0f, car, 0.0f));
  report("3c. 1 mm past +y (0, 0.751, 10) is outside", !insideObjectBox(0.0f, 0.751f, 10.0f, car, 0.0f));
  report("3d. 1 mm past -y (0, -0.751, 10) is outside", !insideObjectBox(0.0f, -0.751f, 10.0f, car, 0.0f));
  report("3e. 1 mm past +z (0, 0, 12.001) is outside", !insideObjectBox(0.0f, 0.0f, 12.001f, car, 0.0f));
  report("3f. 1 mm past -z (0, 0, 7.999) is outside", !insideObjectBox(0.0f, 0.0f, 7.999f, car, 0.0f));

  // ---- 4. one axis out is enough to be outside ----
  report("4a. (0, 0, 12.5): x and y in, z out -> outside", !insideObjectBox(0.0f, 0.0f, 12.5f, car, 0.0f));
  report("4b. (3, 0, 10): y and z in, x out -> outside", !insideObjectBox(3.0f, 0.0f, 10.0f, car, 0.0f));
  report("4c. the vehicle origin (0, 0, 0) is outside", !insideObjectBox(0.0f, 0.0f, 0.0f, car, 0.0f));

  // ---- 5. the margin grows every half size ----
  report("5a. (1.1, 0, 10): outside with margin 0", !insideObjectBox(1.1f, 0.0f, 10.0f, car, 0.0f));
  report("5b. (1.1, 0, 10): inside with margin 0.2", insideObjectBox(1.1f, 0.0f, 10.0f, car, 0.2f));
  report("5c. (1.201, 0, 10): outside with margin 0.2", !insideObjectBox(1.201f, 0.0f, 10.0f, car, 0.2f));
  report("5d. (0, 0.9, 10): inside with margin 0.2 (y grows too)", insideObjectBox(0.0f, 0.9f, 10.0f, car, 0.2f));
  report("5e. (0, 0, 12.15): inside with margin 0.2 (z grows too)", insideObjectBox(0.0f, 0.0f, 12.15f, car, 0.2f));
  report("5f. objectBoxMargin is 0.2 m", objectBoxMargin == 0.2f);

  // ---- 6. the box's turn is used ----
  const ObjectBox carTurned = makeBox(turned, 0.0f, 0.0f, 10.0f, 1.0f, 0.75f, 2.0f);
  report("6a. (0, 0, 11.9), 1.9 m along the straight car's length: inside",
         insideObjectBox(0.0f, 0.0f, 11.9f, car, 0.0f));
  report("6b. the same dot, car turned 90 deg (1.9 m across a 1 m half width): outside",
         !insideObjectBox(0.0f, 0.0f, 11.9f, carTurned, 0.0f));
  report("6c. (1.9, 0, 10), along the turned car's length: inside",
         insideObjectBox(1.9f, 0.0f, 10.0f, carTurned, 0.0f));

  // ---- 7. the box's centre is used, on every axis ----
  const ObjectBox off = makeBox(straight, 5.0f, -1.0f, 20.0f, 0.5f, 0.5f, 0.5f);
  report("7a. box at (5, -1, 20): its centre is inside", insideObjectBox(5.0f, -1.0f, 20.0f, off, 0.0f));
  report("7b. box at (5, -1, 20): (5, 1, 20), 2 m below, is outside", !insideObjectBox(5.0f, 1.0f, 20.0f, off, 0.0f));
  report("7c. box at (5, -1, 20): (0, -1, 20) is outside", !insideObjectBox(0.0f, -1.0f, 20.0f, off, 0.0f));

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
