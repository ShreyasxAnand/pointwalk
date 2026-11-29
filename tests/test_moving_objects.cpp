// CPU test: findMovingObjects and keepMovingBoxes (production/generic/moving_objects.h).
// Five frames. Our vehicle drives 3 m forward and turns 20 deg right per frame,
// so a parked object's vehicle-frame centre changes every frame while its
// world centre does not. Rule under test: an object moves if its centre, in
// the world frame, gets more than minTravel from its first centre (the
// earliest frame it is seen in).
// Run with ./tests/run.sh, or alone:
//   g++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off -Isrc tests/test_moving_objects.cpp -o build/test_moving_objects
//   ./build/test_moving_objects

#include <cmath>
#include <cstdio>
#include <vector>
#include "../production/generic/moving_objects.h"   // findMovingObjects, keepMovingBoxes, movingObjectMinTravel

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

const int numFrames = 5;
const int numObjects = 8;

// Our vehicle at frame f: turned 20 f deg right (about y, down), 3 f m forward along world z.
Transform vehicleToWorldAt(int f) {
  const float a = 20.0f * f * 3.14159265f / 180.0f;
  const float c = cosf(a), s = sinf(a);
  return Transform{{{c, 0, s}, {0, 1, 0}, {-s, 0, c}}, {0.0f, 0.0f, 3.0f * f}};
}

// A box of `object` whose centre is at world (wx, wy, wz) in frame f.
ObjectBox boxAtWorld(int object, int f, float wx, float wy, float wz) {
  Transform worldToVehicle;
  invertTransform(vehicleToWorldAt(f), worldToVehicle);
  float vx, vy, vz;
  applyTransform(wx, wy, wz, worldToVehicle, vx, vy, vz);
  return ObjectBox{object, Transform{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {-vx, -vy, -vz}}, {1.0f, 0.75f, 2.0f}};
}

// A box of `object` at vehicle (vx, vy, vz) in any frame.
ObjectBox boxAtVehicle(int object, float vx, float vy, float vz) {
  return ObjectBox{object, Transform{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {-vx, -vy, -vz}}, {1.0f, 0.75f, 2.0f}};
}

int main() {
  std::vector<Transform> vehicleToWorld(numFrames);
  for (int f = 0; f < numFrames; f++) vehicleToWorld[f] = vehicleToWorldAt(f);

  // Objects, listed in a different order in each frame on purpose:
  //   0 parked at world (2, 0, 20), x jitter 0, 0.1, -0.05, 0.08, 0.02   -> travel 0.1, still
  //   1 drives 2.5 m per frame along world x                              -> travel 10, moving
  //   2 seen in frame 3 only                                              -> travel 0, still
  //   3 never seen                                                        -> travel 0, still
  //   4 rides along at vehicle (0, 0, 8) every frame (world: moves)       -> moving
  //   5 creeps 0.1 m per frame                                            -> travel 0.4, still
  //   6 creeps 0.15 m per frame                                           -> travel 0.6, moving
  //   7 seen in frames 1-3 at x 0, +0.4, -0.4: 0.4 from its first centre  -> still
  //     (0.8 between its two farthest centres: the rule is "from the first")
  const float jitter[numFrames] = {0.0f, 0.1f, -0.05f, 0.08f, 0.02f};
  const float x7[numFrames] = {0.0f, 0.0f, 0.4f, -0.4f, 0.0f};
  std::vector<std::vector<ObjectBox>> boxesOfFrame(numFrames);
  for (int f = 0; f < numFrames; f++) {
    std::vector<ObjectBox>& boxes = boxesOfFrame[f];
    if (f >= 1 && f <= 3) boxes.push_back(boxAtWorld(7, f, -6.0f + x7[f], 0.0f, 30.0f));
    boxes.push_back(boxAtWorld(6, f, 9.0f + 0.15f * f, 0.0f, 5.0f));
    boxes.push_back(boxAtVehicle(4, 0.0f, 0.0f, 8.0f));
    boxes.push_back(boxAtWorld(0, f, 2.0f + jitter[f], 0.0f, 20.0f));
    if (f == 3) boxes.push_back(boxAtWorld(2, f, -4.0f, 0.5f, 12.0f));
    boxes.push_back(boxAtWorld(5, f, -9.0f + 0.1f * f, 0.0f, 5.0f));
    boxes.push_back(boxAtWorld(1, f, 2.5f * f, 0.0f, 40.0f));
  }

  std::vector<bool> moving;
  std::vector<float> travel;
  const bool ok = findMovingObjects(boxesOfFrame, vehicleToWorld, numObjects, 0.5f, moving, travel);
  report("1. returns true on good input", ok);
  report("2. one answer per object (8 moving flags, 8 travels)",
         moving.size() == static_cast<size_t>(numObjects) && travel.size() == static_cast<size_t>(numObjects));
  if (!ok || moving.size() != static_cast<size_t>(numObjects) || travel.size() != static_cast<size_t>(numObjects)) {
    printf("\n%d check(s) failed (stopped early)\n", failures);
    return 1;
  }
  for (int o = 0; o < numObjects; o++) printf("      object %d: travel %.6f m, moving %d\n", o, travel[o], (int)moving[o]);

  const float expected[numObjects] = {0.1f, 10.0f, 0.0f, 0.0f, -1.0f, 0.4f, 0.6f, 0.4f};   // -1: see check 7
  const bool expectedMoving[numObjects] = {false, true, false, false, true, false, true, false};
  char name[240];
  for (int o = 0; o < numObjects; o++) {
    snprintf(name, sizeof name, "3.%d object %d: moving is %d", o, o, (int)expectedMoving[o]);
    report(name, moving[o] == expectedMoving[o]);
  }
  const int withTravel[] = {0, 1, 5, 6, 7};
  for (int o : withTravel) {
    snprintf(name, sizeof name, "4.%d object %d: travel %.2f m within 1e-4 (got %.6f)", o, o, expected[o], travel[o]);
    report(name, fabsf(travel[o] - expected[o]) < 1e-4f);
  }
  report("5. object 2 (seen once): travel exactly 0", travel[2] == 0.0f);
  report("6. object 3 (never seen): travel exactly 0", travel[3] == 0.0f);
  // Object 4 sits at vehicle (0, 0, 8); our vehicle moves 3 m and turns 20 deg
  // per frame, so its world centre moves too. Expected: computed here.
  float farthest = 0.0f, x0, y0, z0;
  applyTransform(0.0f, 0.0f, 8.0f, vehicleToWorld[0], x0, y0, z0);
  for (int f = 1; f < numFrames; f++) {
    float x, y, z;
    applyTransform(0.0f, 0.0f, 8.0f, vehicleToWorld[f], x, y, z);
    farthest = fmaxf(farthest, sqrtf((x - x0) * (x - x0) + (y - y0) * (y - y0) + (z - z0) * (z - z0)));
  }
  snprintf(name, sizeof name, "7. object 4 (rides along): travel %.4f m within 1e-4 (got %.6f)", farthest, travel[4]);
  report(name, fabsf(travel[4] - farthest) < 1e-4f);
  report("8. movingObjectMinTravel is 0.5 m", movingObjectMinTravel == 0.5f);

  // ---- keepMovingBoxes: frame 3's list, moving objects only, order kept ----
  std::vector<ObjectBox> kept = {boxAtVehicle(99, 0, 0, 0)};   // a marker that must be replaced
  keepMovingBoxes(boxesOfFrame[3], moving, kept);
  // Frame 3's list: 7, 6, 4, 0, 2, 5, 1 -> moving: 6, 4, 1.
  const bool keptOk = kept.size() == 3 && kept[0].object == 6 && kept[1].object == 4 && kept[2].object == 1;
  report("9. keepMovingBoxes on frame 3 keeps objects 6, 4, 1, in that order", keptOk);
  report("10. a kept box is copied whole (object 4's vehicleToBox.t is (0, 0, -8))",
         keptOk && kept[1].vehicleToBox.t[0] == 0.0f && kept[1].vehicleToBox.t[1] == 0.0f &&
         kept[1].vehicleToBox.t[2] == -8.0f);

  // ---- bad input: false, outputs left as they were ----
  auto refused = [&](const char* what, const std::vector<std::vector<ObjectBox>>& b,
                     const std::vector<Transform>& v, int n) {
    std::vector<bool> m = {true};
    std::vector<float> t = {7.0f};
    fflush(stdout);
    const bool r = findMovingObjects(b, v, n, 0.5f, m, t);
    fflush(stderr);
    report(what, !r && m.size() == 1 && m[0] && t.size() == 1 && t[0] == 7.0f);
  };
  std::vector<Transform> fourPoses(vehicleToWorld.begin(), vehicleToWorld.begin() + 4);
  refused("11. 5 frames of boxes but 4 poses: false, outputs untouched", boxesOfFrame, fourPoses, numObjects);
  refused("12. numObjects 7 but object 7 is in the boxes: false, outputs untouched", boxesOfFrame, vehicleToWorld, 7);
  std::vector<std::vector<ObjectBox>> negative = boxesOfFrame;
  negative[2][0].object = -1;
  refused("13. an object number -1: false, outputs untouched", negative, vehicleToWorld, numObjects);
  refused("14. numObjects -1: false, outputs untouched", boxesOfFrame, vehicleToWorld, -1);

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
