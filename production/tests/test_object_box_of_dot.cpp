// CPU test: objectBoxOfDot, on hand-built boxes with an exact R. Every pair of boxes is
// tried in both list orders: the answer must not depend on the order.

#include <cmath>
#include <cstdio>
#include "../generic/geometry.h"   // ObjectBox, objectBoxOfDot, invertTransform

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

// A box whose axes are R's columns in the vehicle frame, centred at c.
ObjectBox makeBox(int object, const float R[3][3], float cx, float cy, float cz,
                  float halfX, float halfY, float halfZ) {
  Transform boxToVehicle;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) boxToVehicle.R[i][j] = R[i][j];
  boxToVehicle.t[0] = cx;
  boxToVehicle.t[1] = cy;
  boxToVehicle.t[2] = cz;
  ObjectBox box;
  box.object = object;
  invertTransform(boxToVehicle, box.vehicleToBox);
  box.halfSize[0] = halfX;
  box.halfSize[1] = halfY;
  box.halfSize[2] = halfZ;
  return box;
}

// The object number that owns the dot (-1: none), and the dot in its box frame.
int ownerOf(float x, float y, float z, const ObjectBox* boxes, int numBoxes, float margin,
            float& xb, float& yb, float& zb) {
  const int i = objectBoxOfDot(x, y, z, boxes, numBoxes, margin, xb, yb, zb);
  if (i < -1 || i >= numBoxes) return -2;   // not an index and not -1
  return i < 0 ? -1 : boxes[i].object;
}

bool near(float a, float b) { return fabsf(a - b) < 1e-6f; }

// The dot against boxes (first, second) and (second, first): both must give this owner and box-frame dot.
void checkPair(const char* name, const ObjectBox& first, const ObjectBox& second,
               float x, float y, float z, float margin,
               int wantObject, float wantXb, float wantYb, float wantZb) {
  const ObjectBox orders[2][2] = {{first, second}, {second, first}};
  for (int o = 0; o < 2; o++) {
    float xb = 99.0f, yb = 99.0f, zb = 99.0f;
    const int got = ownerOf(x, y, z, orders[o], 2, margin, xb, yb, zb);
    char line[256];
    snprintf(line, sizeof line, "%s, list order %d: owner %d (want %d), box-frame dot (%g, %g, %g) (want (%g, %g, %g))",
             name, o + 1, got, wantObject, xb, yb, zb, wantXb, wantYb, wantZb);
    report(line, got == wantObject && near(xb, wantXb) && near(yb, wantYb) && near(zb, wantZb));
  }
}

int main() {
  const float straight[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  // Turned 90 deg right: box x -> vehicle (0, 0, -1), box y -> (0, 1, 0), box z -> (1, 0, 0).
  const float turned[3][3] = {{0, 0, 1}, {0, 1, 0}, {-1, 0, 0}};
  const float margin = 0.2f;
  float xb, yb, zb;

  // Object 7: a car 2 m wide, 1.5 m tall, 4 m long, 10 m ahead. Real box x -1 .. 1, with margin -1.2 .. 1.2.
  const ObjectBox car = makeBox(7, straight, 0.0f, 0.0f, 10.0f, 1.0f, 0.75f, 2.0f);

  // ---- 1. one box or none ----
  report("1a. no boxes: -1", objectBoxOfDot(0.0f, 0.0f, 10.0f, nullptr, 0, margin, xb, yb, zb) == -1);
  report("1b. (5, 0, 10) is in no box: -1", objectBoxOfDot(5.0f, 0.0f, 10.0f, &car, 1, margin, xb, yb, zb) == -1);
  {
    const int i = objectBoxOfDot(0.5f, -0.25f, 11.0f, &car, 1, margin, xb, yb, zb);
    report("1c. (0.5, -0.25, 11) is in the car: index 0, box-frame dot (0.5, -0.25, 1)",
           i == 0 && near(xb, 0.5f) && near(yb, -0.25f) && near(zb, 1.0f));
  }
  {
    const int i = objectBoxOfDot(1.1f, 0.0f, 10.0f, &car, 1, margin, xb, yb, zb);
    report("1d. (1.1, 0, 10) is in the car's margin only: index 0, box-frame dot (1.1, 0, 0)",
           i == 0 && near(xb, 1.1f) && near(yb, 0.0f) && near(zb, 0.0f));
  }
  report("1e. (1.1, 0, 10) with margin 0: -1", objectBoxOfDot(1.1f, 0.0f, 10.0f, &car, 1, 0.0f, xb, yb, zb) == -1);
  report("1f. (1.201, 0, 10), 1 mm past the margin: -1",
         objectBoxOfDot(1.201f, 0.0f, 10.0f, &car, 1, margin, xb, yb, zb) == -1);
  {
    const ObjectBox carTurned = makeBox(7, turned, 0.0f, 0.0f, 10.0f, 1.0f, 0.75f, 2.0f);
    const int i = objectBoxOfDot(1.5f, 0.0f, 9.5f, &carTurned, 1, margin, xb, yb, zb);
    report("1g. turned car, (1.5, 0, 9.5): index 0, box-frame dot (0.5, 0, 1.5)",
           i == 0 && near(xb, 0.5f) && near(yb, 0.0f) && near(zb, 1.5f));
  }

  // ---- 2. real box beats margin, even when the margin box's centre is nearer ----
  // Object 3: a pedestrian at x 1.5. Real box x 1.1 .. 1.9, with margin 0.9 .. 2.1.
  const ObjectBox person = makeBox(3, straight, 1.5f, 0.0f, 10.0f, 0.4f, 0.9f, 0.4f);
  checkPair("2a. (0.95, 0, 10): car real (0.95 from its centre), person margin (0.55): the car",
            car, person, 0.95f, 0.0f, 10.0f, margin, 7, 0.95f, 0.0f, 0.0f);
  // Object 4: a long box at x 3. Real box x 1.1 .. 4.9.
  const ObjectBox wide = makeBox(4, straight, 3.0f, 0.0f, 10.0f, 1.9f, 0.75f, 2.0f);
  checkPair("2b. (1.15, 0, 10): car margin (1.15 from its centre), wide box real (1.85): the wide box",
            car, wide, 1.15f, 0.0f, 10.0f, margin, 4, -1.85f, 0.0f, 0.0f);

  // ---- 3. in the margin of both, the real box of neither: nearest centre ----
  // Object 5: a second car at x 2.3. Real box x 1.3 .. 3.3, with margin 1.1 .. 3.5.
  const ObjectBox car2 = makeBox(5, straight, 2.3f, 0.0f, 10.0f, 1.0f, 0.75f, 2.0f);
  checkPair("3a. (1.12, 0, 10): 1.12 from the car, 1.18 from car 2: the car",
            car, car2, 1.12f, 0.0f, 10.0f, margin, 7, 1.12f, 0.0f, 0.0f);
  checkPair("3b. (1.18, 0, 10): 1.18 from the car, 1.12 from car 2: car 2",
            car, car2, 1.18f, 0.0f, 10.0f, margin, 5, -1.12f, 0.0f, 0.0f);

  // ---- 4. in the real box of both: nearest centre ----
  // Object 6: a box at x 1.5 overlapping the car. Real box x 0.5 .. 2.5.
  const ObjectBox overlap = makeBox(6, straight, 1.5f, 0.0f, 10.0f, 1.0f, 0.75f, 2.0f);
  checkPair("4a. (0.6, 0, 10): 0.6 from the car, 0.9 from the overlapping box: the car",
            car, overlap, 0.6f, 0.0f, 10.0f, margin, 7, 0.6f, 0.0f, 0.0f);
  checkPair("4b. (0.9, 0, 10): 0.9 from the car, 0.6 from the overlapping box: the overlapping box",
            car, overlap, 0.9f, 0.0f, 10.0f, margin, 6, -0.6f, 0.0f, 0.0f);

  // ---- 5. a box the dot is not in never wins, wherever it is in the list ----
  const ObjectBox farAway = makeBox(9, straight, 0.0f, 0.0f, 50.0f, 1.0f, 0.75f, 2.0f);
  checkPair("5a. (0.5, 0, 10) with a far box in the list: the car",
            car, farAway, 0.5f, 0.0f, 10.0f, margin, 7, 0.5f, 0.0f, 0.0f);

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
