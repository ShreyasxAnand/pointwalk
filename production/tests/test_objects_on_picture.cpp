// CPU test: objectsOnPicture: one row per track at a clock time: present, pose joined with the camera, step;
// a track with a fixed entry is present at every time, at that entry's pose.

#include <cstdio>
#include <cstring>
#include <vector>
#include "../generic/worldstate.h"   // objectsOnPicture

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

// A path entry: the box is not turned and its centre is at (x, 0, z) in the world.
PathEntry entry(int frame, double time, float x, float z) {
  PathEntry e = PathEntry();
  e.frame = frame;
  e.time = time;
  for (int i = 0; i < 3; i++) e.boxToWorld.R[i][i] = 1.0f;
  e.boxToWorld.t[0] = x;
  e.boxToWorld.t[2] = z;
  return e;
}

// Track 0: a car seen at 0.0, 0.1, 0.2 s, driving along z. Track 1: a pedestrian seen at 0.1, 0.2, 0.3 s.
// Track 2: a sign seen at 0.0 s only. Shape 3 (a cyclist) has no track.
ObjectSet sample() {
  ObjectSet set;
  set.shapes.resize(4);
  set.shapes[0].type = objectVehicle;
  set.shapes[1].type = objectPedestrian;
  set.shapes[2].type = objectSign;
  set.shapes[3].type = objectCyclist;
  set.tracks.resize(3);
  set.tracks[0].shape = 0;
  set.tracks[0].entries = {entry(0, 0.0, 2.0f, 10.0f), entry(1, 0.1, 2.0f, 11.0f), entry(2, 0.2, 2.0f, 12.0f)};
  set.tracks[1].shape = 1;
  set.tracks[1].entries = {entry(1, 0.1, -3.0f, 5.0f), entry(2, 0.2, -3.0f, 5.5f), entry(3, 0.3, -3.0f, 6.0f)};
  set.tracks[2].shape = 2;
  set.tracks[2].entries = {entry(0, 0.0, 0.0f, 30.0f)};
  return set;
}

// The row's pose takes the box centre to (x, y, z) in the camera frame, exactly.
bool centreAt(const ObjectOnPicture& row, float x, float y, float z) {
  float xc, yc, zc;
  applyTransform(0.0f, 0.0f, 0.0f, row.boxToCamera, xc, yc, zc);
  return xc == x && yc == y && zc == z;
}

int main() {
  const ObjectSet set = sample();
  Transform worldToCamera;
  setPose(worldToCamera, 1.0f, 0.0f, 4.0f, 0.0f, 0.0f);   // camera at (1, 0, 4), facing +z, level
  std::vector<ObjectOnPicture> rows;
  const std::vector<int> none(3, -1);   // no track is fixed

  // ---- a. clock 0.0 ----
  objectsOnPicture(set, none, 0.0, worldToCamera, rows);
  report("a1. three tracks give three rows", rows.size() == 3);
  report("a2. the car is present, 1 m right and 6 m ahead of the camera, every step drawn",
         rows.size() == 3 && rows[0].present == 1 && centreAt(rows[0], 1.0f, 0.0f, 6.0f) && rows[0].onlyStep == -1);
  report("a3. the pedestrian is not present yet", rows.size() == 3 && rows[1].present == 0);
  report("a4. the sign is present, every step drawn",
         rows.size() == 3 && rows[2].present == 1 && centreAt(rows[2], -1.0f, 0.0f, 26.0f) && rows[2].onlyStep == -1);

  // ---- b. clock 0.16: nearest entries are the car's 0.2 and the pedestrian's 0.2 ----
  objectsOnPicture(set, none, 0.16, worldToCamera, rows);
  report("b1. the car has moved to 8 m ahead", rows.size() == 3 && rows[0].present == 1 && centreAt(rows[0], 1.0f, 0.0f, 8.0f));
  report("b2. the pedestrian is present, 4 m left and 1.5 m ahead, drawing step 1 only",
         rows.size() == 3 && rows[1].present == 1 && centreAt(rows[1], -4.0f, 0.0f, 1.5f) && rows[1].onlyStep == 1);
  report("b3. the sign is gone", rows.size() == 3 && rows[2].present == 0);

  // ---- c. clock 0.3: only the pedestrian is left, at its last step ----
  objectsOnPicture(set, none, 0.3, worldToCamera, rows);
  report("c1. the car is gone", rows.size() == 3 && rows[0].present == 0);
  report("c2. the pedestrian draws step 2 only", rows.size() == 3 && rows[1].present == 1 && rows[1].onlyStep == 2);

  // ---- d. the camera turned: the pose is composeTransforms(boxToWorld, worldToCamera), bit for bit ----
  setPose(worldToCamera, -2.0f, -1.5f, 3.0f, 0.7f, -0.2f);
  objectsOnPicture(set, none, 0.1, worldToCamera, rows);
  Transform want;
  composeTransforms(set.tracks[0].entries[1].boxToWorld, worldToCamera, want);
  report("d1. camera turned and tilted: the car's pose is its entry joined with the camera",
         rows.size() == 3 && memcmp(&rows[0].boxToCamera, &want, sizeof(Transform)) == 0);

  // ---- e. rows from an earlier call are replaced; no tracks gives no rows ----
  objectsOnPicture(ObjectSet(), std::vector<int>(), 0.1, worldToCamera, rows);
  report("e1. a set with no tracks gives no rows", rows.empty());

  // ---- f. fixed tracks: the car at its entry 1, the sign at its entry 0; the pedestrian as before ----
  setPose(worldToCamera, 1.0f, 0.0f, 4.0f, 0.0f, 0.0f);
  const std::vector<int> fixed = {1, -1, 0};
  objectsOnPicture(set, fixed, 0.0, worldToCamera, rows);
  report("f1. clock 0.0: the fixed car is at its entry 1 (7 m ahead), not at its entry for 0.0 (6 m)",
         rows.size() == 3 && rows[0].present == 1 && centreAt(rows[0], 1.0f, 0.0f, 7.0f) && rows[0].onlyStep == -1);
  report("f2. clock 0.0: the pedestrian is still not present", rows.size() == 3 && rows[1].present == 0);
  objectsOnPicture(set, fixed, 15.0, worldToCamera, rows);
  report("f3. clock 15.0, long after every path: the fixed car is present, still 7 m ahead",
         rows.size() == 3 && rows[0].present == 1 && centreAt(rows[0], 1.0f, 0.0f, 7.0f) && rows[0].onlyStep == -1);
  report("f4. clock 15.0: the fixed sign is present at its entry 0",
         rows.size() == 3 && rows[2].present == 1 && centreAt(rows[2], -1.0f, 0.0f, 26.0f));
  report("f5. clock 15.0: the pedestrian is gone", rows.size() == 3 && rows[1].present == 0);

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
