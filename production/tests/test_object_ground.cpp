// CPU test: objectDotsOffGround on one hand-built car over flat ground.

#include <cstdio>
#include <vector>
#include "../generic/object_ground.h"   // objectDotsOffGround, ObjectSet, HeightGrid, groundYAt

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

PathEntry entryAt(int frame, float tx, float ty, float tz) {
  PathEntry e;
  e.frame = frame;
  e.time = frame * 0.1;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) e.boxToWorld.R[i][j] = i == j ? 1.0f : 0.0f;
  e.boxToWorld.t[0] = tx;
  e.boxToWorld.t[1] = ty;
  e.boxToWorld.t[2] = tz;
  return e;
}

int main() {
  // Ground: 20 x 20 cells of 0.5 m from (0, 0); flat at world y = 1.5 (y is down), except no ground for x >= 8.
  HeightGrid grid = {0.0f, 0.0f, 0.5f, 20, 20, 2.0f};
  std::vector<float> heights(20 * 20, 0.5f);
  for (int iz = 0; iz < 20; iz++)
    for (int ix = 16; ix < 20; ix++) heights[iz * 20 + ix] = heightGridNone;
  float gy = 0.0f;
  report("0. the test's ground is at y 1.5 at (5, 5)", groundYAt(heights.data(), grid, 5.0f, 5.0f, gy) && gy == 1.5f);

  // A car whose box centre is 0.75 m above the ground: box-frame y 0.75 is the ground.
  ObjectSet set;
  ObjectShape car;
  car.type = objectVehicle;
  car.halfSize[0] = 1.0f; car.halfSize[1] = 0.75f; car.halfSize[2] = 2.0f;
  car.name = "car";
  //            box-frame dot           step  world y   above ground
  car.dots = {{0.0f, 0.0f, 0.0f},    // 0     0.75      0.75   stays
              {0.5f, 0.5f, 0.0f},    // 0     1.25      0.25   stays
              {0.5f, 0.64f, 0.0f},   // 0     1.39      0.11   stays
              {0.5f, 0.66f, 0.0f},   // 0     1.41      0.09   goes
              {0.5f, 0.9f, 0.0f},    // 0     1.65      -0.15  goes (under the ground)
              {0.5f, 0.66f, 0.0f},   // 1     the car is 5 m further in x there, over no ground: stays
              {0.5f, 0.5f, 0.0f},    // 2     the car sits 0.2 m lower at step 2: world y 1.45, above 0.05: goes
              {0.5f, 0.3f, 0.0f},    // 2     world y 1.25: stays
              {0.5f, 0.9f, 0.0f}};   // 3     no path entry for step 3: stays
  car.colors = {{1, 0, 0}, {2, 0, 0}, {3, 0, 0}, {4, 0, 0}, {5, 0, 0}, {6, 0, 0}, {7, 0, 0}, {8, 0, 0}, {9, 0, 0}};
  car.steps = {0, 0, 0, 0, 0, 1, 2, 2, 3};
  ObjectShape loose = car;   // the same dots but no track: nothing can be placed, so everything stays
  loose.name = "no track";
  set.shapes = {car, loose};
  ObjectTrack track;
  track.shape = 0;
  track.entries = {entryAt(0, 4.0f, 0.75f, 5.0f), entryAt(1, 9.0f, 0.75f, 5.0f), entryAt(2, 4.0f, 0.95f, 5.0f)};
  set.tracks = {track};

  const size_t removed = objectDotsOffGround(set, heights, grid, 0.1f);
  char name[200];
  snprintf(name, sizeof name, "1. 3 dots removed (got %zu)", removed);
  report(name, removed == 3);
  const ObjectShape& out = set.shapes[0];
  bool kept = out.dots.size() == 6 && out.colors.size() == 6 && out.steps.size() == 6;
  const unsigned char wantRed[6] = {1, 2, 3, 6, 8, 9};
  const int wantStep[6] = {0, 0, 0, 1, 2, 3};
  for (int i = 0; kept && i < 6; i++) kept = out.colors[i].r == wantRed[i] && out.steps[i] == wantStep[i];
  report("2. the 6 kept dots are dots 1, 2, 3, 6, 8, 9, in order, each with its own colour and step", kept);
  report("3. a kept dot is unchanged: the third is still (0.5, 0.64, 0)",
         kept && out.dots[2].x == 0.5f && out.dots[2].y == 0.64f && out.dots[2].z == 0.0f);
  report("4. the shape with no track keeps all 9 dots", set.shapes[1].dots.size() == 9 && set.shapes[1].steps.size() == 9);
  report("5. size, type, name and the track are untouched",
         out.type == objectVehicle && out.halfSize[1] == 0.75f && out.name == "car" && set.tracks[0].entries.size() == 3);
  report("6. the cleaned set can still be written (lists the same length, steps sorted)", objectSetProblem(set) == nullptr);

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
