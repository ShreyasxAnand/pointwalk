// CPU test: boxToWorld, one entry of an object's path, on hand-built boxes and vehicle poses.

#include <cmath>
#include <cstdio>
#include "../generic/geometry.h"   // ObjectBox, Transform, boxToWorld, applyTransform, invertTransform

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

// A transform whose R is given and whose t is (tx, ty, tz).
Transform makeTransform(const float R[3][3], float tx, float ty, float tz) {
  Transform T;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) T.R[i][j] = R[i][j];
  T.t[0] = tx;
  T.t[1] = ty;
  T.t[2] = tz;
  return T;
}

// A box whose axes are R's columns in the vehicle frame, centred at c.
ObjectBox makeBox(const float R[3][3], float cx, float cy, float cz) {
  ObjectBox box;
  box.object = 0;
  box.type = objectVehicle;
  invertTransform(makeTransform(R, cx, cy, cz), box.vehicleToBox);
  box.halfSize[0] = 1.0f;
  box.halfSize[1] = 0.75f;
  box.halfSize[2] = 2.0f;
  return box;
}

// A turn of `angle` radians to the right about y (down): forward (z) swings toward +x.
void turnRight(float angle, float R[3][3]) {
  const float c = cosf(angle), s = sinf(angle);
  const float M[3][3] = {{c, 0, s}, {0, 1, 0}, {-s, 0, c}};
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) R[i][j] = M[i][j];
}

// The box-frame dot (xb, yb, zb) through boxToWorld must land on world (wx, wy, wz) within tolerance.
void checkDot(const char* what, const ObjectBox& box, const Transform& vehicleToWorld,
              float xb, float yb, float zb, float wx, float wy, float wz, float tolerance) {
  Transform path;
  boxToWorld(box, vehicleToWorld, path);
  float x, y, z;
  applyTransform(xb, yb, zb, path, x, y, z);
  char name[240];
  snprintf(name, sizeof name, "%s: box-frame (%g, %g, %g) -> world (%g, %g, %g), want (%g, %g, %g)",
           what, xb, yb, zb, x, y, z, wx, wy, wz);
  report(name, fabsf(x - wx) <= tolerance && fabsf(y - wy) <= tolerance && fabsf(z - wz) <= tolerance);
}

int main() {
  const float straight[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  // Turned 90 deg right: x -> (0, 0, -1), y -> (0, 1, 0), z (forward) -> (1, 0, 0).
  const float turned[3][3] = {{0, 0, 1}, {0, 1, 0}, {-1, 0, 0}};

  // ---- a. vehicle at the world origin, facing world +z ----
  {
    const Transform vehicleToWorld = makeTransform(straight, 0, 0, 0);
    const ObjectBox car = makeBox(straight, 0, 0, 10);
    checkDot("a1. car 10 m ahead, its centre", car, vehicleToWorld, 0, 0, 0, 0, 0, 10, 0.0f);
    checkDot("a2. car 10 m ahead, a dot off its centre", car, vehicleToWorld, 0.5f, -0.25f, 1, 0.5f, -0.25f, 11, 0.0f);
  }

  // ---- b. vehicle moved to world (100, 0, 50), still facing +z ----
  {
    const Transform vehicleToWorld = makeTransform(straight, 100, 0, 50);
    const ObjectBox car = makeBox(straight, 0, 0, 10);
    checkDot("b1. the vehicle's position is added", car, vehicleToWorld, 0, 0, 0, 100, 0, 60, 0.0f);
  }

  // ---- c. vehicle at (100, 0, 50) facing world +x ----
  {
    const Transform vehicleToWorld = makeTransform(turned, 100, 0, 50);
    const ObjectBox car = makeBox(straight, 0, 0, 10);
    checkDot("c1. car 10 m ahead of a vehicle facing +x, its centre", car, vehicleToWorld, 0, 0, 0, 110, 0, 50, 0.0f);
    checkDot("c2. the same car, 1 m to its right", car, vehicleToWorld, 1, 0, 0, 110, 0, 49, 0.0f);
  }

  // ---- d. a turned box seen from a turned vehicle ----
  {
    const Transform vehicleToWorld = makeTransform(turned, 100, 0, 50);
    const ObjectBox car = makeBox(turned, 5, 0, 5);   // centre at vehicle (5, 0, 5), its forward = vehicle +x
    checkDot("d1. 2 m toward the car's front", car, vehicleToWorld, 0, 0, 2, 105, 0, 43, 0.0f);
  }

  // ---- e. any vehicle-frame dot: through the box frame and the path = straight to world ----
  {
    float Rv[3][3], Rb[3][3];
    turnRight(0.3f, Rv);
    turnRight(-1.1f, Rb);
    const Transform vehicleToWorld = makeTransform(Rv, 37.5f, -1.25f, 212.0f);
    const ObjectBox car = makeBox(Rb, -6.0f, 0.4f, 14.5f);
    Transform path;
    boxToWorld(car, vehicleToWorld, path);
    const float dots[4][3] = {{-6.0f, 0.4f, 14.5f}, {-5.2f, 0.1f, 15.0f}, {-7.5f, 1.0f, 13.0f}, {0, 0, 0}};
    float worst = 0.0f;
    for (int i = 0; i < 4; i++) {
      float xb, yb, zb, x1, y1, z1, x2, y2, z2;
      applyTransform(dots[i][0], dots[i][1], dots[i][2], car.vehicleToBox, xb, yb, zb);
      applyTransform(xb, yb, zb, path, x1, y1, z1);
      applyTransform(dots[i][0], dots[i][1], dots[i][2], vehicleToWorld, x2, y2, z2);
      worst = fmaxf(worst, fmaxf(fabsf(x1 - x2), fmaxf(fabsf(y1 - y2), fabsf(z1 - z2))));
    }
    char name[240];
    snprintf(name, sizeof name, "e1. 4 dots, vehicle -> box -> world vs vehicle -> world: largest gap %g m (limit 1e-4)", worst);
    report(name, worst <= 1e-4f);
  }

  // ---- f. a parked car seen from two places has one path entry ----
  {
    const ObjectBox seenFromStart = makeBox(straight, 0, 0, 10);   // vehicle at world z 0
    const ObjectBox seenLater = makeBox(straight, 0, 0, 6);        // vehicle at world z 4
    Transform first, second;
    boxToWorld(seenFromStart, makeTransform(straight, 0, 0, 0), first);
    boxToWorld(seenLater, makeTransform(straight, 0, 0, 4), second);
    float gap = 0.0f;
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) gap = fmaxf(gap, fabsf(first.R[i][j] - second.R[i][j]));
      gap = fmaxf(gap, fabsf(first.t[i] - second.t[i]));
    }
    char name[240];
    snprintf(name, sizeof name, "f1. parked car, vehicle 4 m further on: the two entries differ by %g (want 0)", gap);
    report(name, gap == 0.0f);
    report("f2. and that entry puts the car's centre at world z 10", first.t[2] == 10.0f);
  }

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
