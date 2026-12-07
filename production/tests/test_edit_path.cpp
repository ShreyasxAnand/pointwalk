// CPU test: bendPath and aimPath (sim/paths.h): moving a path's entries on the ground and turning them along it.

#include <cmath>
#include <cstdio>
#include <vector>
#include "../sim/paths.h"   // bendPath, aimPath

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

bool near(float a, float b) { return fabsf(a - b) < 1e-4f; }

// A path entry with its box centre at (x, y, z), its length axis turned `yaw` radians from world z towards x.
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

// 11 entries along z, one metre apart, at height 0.5, entry i at time i / 10.
std::vector<PathEntry> straight() {
  std::vector<PathEntry> path;
  for (int i = 0; i <= 10; i++) {
    path.push_back(at(0, 0.5f, static_cast<float>(i)));
    path.back().time = 0.1 * i;
    path.back().frame = i;
  }
  return path;
}

// The yaw an entry is turned to, as setPose counts it.
float yawOf(const PathEntry& e) { return atan2f(e.boxToWorld.R[0][2], e.boxToWorld.R[2][2]); }

bool sameTurn(const PathEntry& a, const PathEntry& b) {
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      if (a.boxToWorld.R[i][j] != b.boxToWorld.R[i][j]) return false;
  return true;
}

int main() {
  // Bend: the handle moves all the way, its neighbours less, entries `reach` away or more not at all.
  std::vector<PathEntry> p = straight();
  bendPath(p.data(), 11, 5, 2.0f, 1.0f, 4);
  report("a1. the handle moves by the whole (dx, dz)", near(p[5].boxToWorld.t[0], 2.0f) && near(p[5].boxToWorld.t[2], 6.0f));
  report("a2. two entries away, half of reach 4: half the move", near(p[3].boxToWorld.t[0], 1.0f) && near(p[3].boxToWorld.t[2], 3.5f) &&
                                                                 near(p[7].boxToWorld.t[0], 1.0f) && near(p[7].boxToWorld.t[2], 7.5f));
  // 0.5 * (1 + cos(pi / 4)) = 0.853553
  report("a3. one entry away: 0.853553 of the move", near(p[4].boxToWorld.t[0], 1.707107f) && near(p[6].boxToWorld.t[0], 1.707107f));
  report("a4. reach entries away: not moved", near(p[1].boxToWorld.t[0], 0.0f) && near(p[1].boxToWorld.t[2], 1.0f) &&
                                              near(p[9].boxToWorld.t[0], 0.0f) && near(p[9].boxToWorld.t[2], 9.0f));
  report("a5. further away: not moved", near(p[0].boxToWorld.t[0], 0.0f) && near(p[10].boxToWorld.t[0], 0.0f));
  bool untouched = true;
  const std::vector<PathEntry> before = straight();
  for (int i = 0; i <= 10; i++)
    untouched = untouched && p[i].boxToWorld.t[1] == 0.5f && p[i].time == before[i].time && p[i].frame == i && sameTurn(p[i], before[i]);
  report("a6. heights, times, frames and rotations are left alone", untouched);

  p = straight();
  bendPath(p.data(), 11, 0, 3.0f, 0.0f, 2);
  report("b1. a handle at the start: entry 0 whole, entry 1 half, entry 2 not", near(p[0].boxToWorld.t[0], 3.0f) &&
                                                                              near(p[1].boxToWorld.t[0], 1.5f) && near(p[2].boxToWorld.t[0], 0.0f));

  p = straight();
  bendPath(p.data(), 11, 5, -1.0f, 2.0f, 0);
  bool allMoved = true;
  for (int i = 0; i <= 10; i++) allMoved = allMoved && near(p[i].boxToWorld.t[0], -1.0f) && near(p[i].boxToWorld.t[2], i + 2.0f);
  report("c1. reach 0: every entry moves by the whole (dx, dz)", allMoved);

  bendPath(p.data(), 0, 0, 1.0f, 1.0f, 3);
  report("c2. no entries: nothing happens", true);

  // Aim: each entry in first..last faces from the entry before it to the entry after it.
  std::vector<PathEntry> q;
  for (int i = 0; i <= 4; i++) q.push_back(at(static_cast<float>(i), 0, 0, 0.0f));   // along x, but facing z
  aimPath(q.data(), 5, 1, 3);
  const float halfPi = 1.5707964f;
  report("d1. a path along x: entries 1 to 3 now face x (yaw pi / 2)", near(yawOf(q[1]), halfPi) && near(yawOf(q[2]), halfPi) && near(yawOf(q[3]), halfPi));
  report("d2. entries outside first..last keep their rotation", near(yawOf(q[0]), 0.0f) && near(yawOf(q[4]), 0.0f));
  report("d3. the rotation is a turn about the vertical only", near(q[2].boxToWorld.R[1][1], 1.0f) && near(q[2].boxToWorld.R[0][0], cosf(halfPi)) &&
                                                               near(q[2].boxToWorld.R[2][0], -1.0f) && near(q[2].boxToWorld.R[0][1], 0.0f) &&
                                                               near(q[2].boxToWorld.R[1][0], 0.0f) && near(q[2].boxToWorld.R[1][2], 0.0f) &&
                                                               near(q[2].boxToWorld.R[2][1], 0.0f));

  std::vector<PathEntry> corner = {at(0, 0, 0), at(0, 0, 1), at(1, 0, 1)};
  aimPath(corner.data(), 3, 0, 2);
  report("e1. the first entry faces the second (yaw 0)", near(yawOf(corner[0]), 0.0f));
  report("e2. the corner entry faces from the one before to the one after (yaw pi / 4)", near(yawOf(corner[1]), 0.7853982f));
  report("e3. the last entry faces away from the one before it (yaw pi / 2)", near(yawOf(corner[2]), halfPi));

  std::vector<PathEntry> standing = {at(2, 0, 2, 0.3f), at(2, 0, 2, 0.3f), at(2, 0, 2, 0.3f)};
  const std::vector<PathEntry> standingBefore = standing;
  aimPath(standing.data(), 3, 0, 2);
  report("f1. standing still (neighbours under 1 cm apart): the rotation is kept",
         sameTurn(standing[0], standingBefore[0]) && sameTurn(standing[1], standingBefore[1]) && sameTurn(standing[2], standingBefore[2]));

  std::vector<PathEntry> r;
  for (int i = 0; i <= 4; i++) r.push_back(at(static_cast<float>(i), 0, 0, 0.0f));
  aimPath(r.data(), 5, -3, 99);
  report("g1. first and last outside the path are cut to it: every entry faces x", near(yawOf(r[0]), halfPi) && near(yawOf(r[4]), halfPi));
  aimPath(r.data(), 0, 0, 0);
  report("g2. no entries: nothing happens", true);

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
