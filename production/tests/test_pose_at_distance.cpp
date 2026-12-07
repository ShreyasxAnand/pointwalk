// CPU test: poseAtDistance (sim/paths.h): the box -> world pose at a distance (metres) along a path.

#include <cmath>
#include <cstdio>
#include <vector>
#include "../sim/paths.h"   // poseAtDistance

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

bool near(float a, float b) { return fabsf(a - b) < 1e-4f; }

// A path entry with its box centre at (x, y, z) in the world, turned `yaw` radians about the vertical.
PathEntry at(float x, float y, float z, float yaw = 0.0f) {
  PathEntry e = PathEntry();
  e.boxToWorld.R[0][0] = cosf(yaw);
  e.boxToWorld.R[0][2] = sinf(yaw);
  e.boxToWorld.R[1][1] = 1.0f;
  e.boxToWorld.R[2][0] = -sinf(yaw);
  e.boxToWorld.R[2][2] = cosf(yaw);
  e.boxToWorld.t[0] = x;
  e.boxToWorld.t[1] = y;
  e.boxToWorld.t[2] = z;
  return e;
}

bool centreIs(const Transform& b, float x, float y, float z) { return near(b.t[0], x) && near(b.t[1], y) && near(b.t[2], z); }

bool sameTurn(const Transform& a, const Transform& b) {
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      if (!near(a.R[i][j], b.R[i][j])) return false;
  return true;
}

int main() {
  // 2 m along z, a stop, then 4 m along x. The first entry is turned 0.3, the others 1.2.
  const std::vector<PathEntry> path = {at(0, 0, 0, 0.3f), at(0, 0, 2, 1.2f), at(0, 0, 2, 1.2f), at(4, 0, 2, 1.2f)};
  const std::vector<float> distances = {0, 2, 2, 6};
  Transform pose;

  report("a1. distance 0: true, the first centre", poseAtDistance(path.data(), distances.data(), 4, 0.0f, pose) && centreIs(pose, 0, 0, 0));
  report("a2. distance 1: halfway to the second centre", poseAtDistance(path.data(), distances.data(), 4, 1.0f, pose) && centreIs(pose, 0, 0, 1));
  report("a3. distance 1 (halfway): turned as the entry before it", sameTurn(pose, path[0].boxToWorld));
  report("a4. distance 2 (the stop): that centre", poseAtDistance(path.data(), distances.data(), 4, 2.0f, pose) && centreIs(pose, 0, 0, 2));
  report("a5. distance 4: halfway along the last piece", poseAtDistance(path.data(), distances.data(), 4, 4.0f, pose) && centreIs(pose, 2, 0, 2));
  report("a6. distance 4 (halfway): turned as the entry before it", sameTurn(pose, path[2].boxToWorld));
  report("a7. distance 6: the last centre", poseAtDistance(path.data(), distances.data(), 4, 6.0f, pose) && centreIs(pose, 4, 0, 2));
  report("a8. distance 6: turned as the last entry", sameTurn(pose, path[3].boxToWorld));
  report("a9. distance 1.5 (nearer the second): turned as the second", poseAtDistance(path.data(), distances.data(), 4, 1.5f, pose) && sameTurn(pose, path[1].boxToWorld));
  report("a10. distance 0.5 (nearer the first): turned as the first", poseAtDistance(path.data(), distances.data(), 4, 0.5f, pose) && sameTurn(pose, path[0].boxToWorld));

  report("b1. below 0: true, the first centre", poseAtDistance(path.data(), distances.data(), 4, -1.0f, pose) && centreIs(pose, 0, 0, 0));
  report("b2. past the end: false", !poseAtDistance(path.data(), distances.data(), 4, 6.5f, pose));
  report("b3. no entries: false", !poseAtDistance(nullptr, nullptr, 0, 0.0f, pose));

  const std::vector<PathEntry> hill = {at(0, 0, 0), at(0, 1, 2)};
  const std::vector<float> hillDistances = {0, 2};
  report("c1. height goes evenly between entries: y 0.5 at distance 1", poseAtDistance(hill.data(), hillDistances.data(), 2, 1.0f, pose) && centreIs(pose, 0, 0.5f, 1));

  const std::vector<PathEntry> one = {at(3, 0, 5)};
  const std::vector<float> oneDistance = {0};
  report("d1. one entry, distance 0: its centre", poseAtDistance(one.data(), oneDistance.data(), 1, 0.0f, pose) && centreIs(pose, 3, 0, 5));

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
