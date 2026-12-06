// CPU test: pathDistances (sim/paths.h): per path entry, the metres travelled since the first entry, on the ground
// (world x-z; y ignored), as straight lines between neighbouring entries.

#include <cmath>
#include <cstdio>
#include <vector>
#include "../sim/paths.h"   // pathDistances

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

bool near(float a, float b) { return fabsf(a - b) < 1e-4f; }

// A path entry with its box centre at (x, y, z) in the world.
PathEntry at(float x, float y, float z) {
  PathEntry e = PathEntry();
  for (int i = 0; i < 3; i++) e.boxToWorld.R[i][i] = 1.0f;
  e.boxToWorld.t[0] = x;
  e.boxToWorld.t[1] = y;
  e.boxToWorld.t[2] = z;
  return e;
}

int main() {
  std::vector<float> s;

  const std::vector<PathEntry> straight = {at(0, 0, 0), at(0, 0, 1), at(0, 0, 2.5f), at(0, 0, 4)};
  pathDistances(straight.data(), 4, s);
  report("a1. one value per entry", s.size() == 4);
  report("a2. straight along z: 0, 1, 2.5, 4", s.size() == 4 && near(s[0], 0) && near(s[1], 1) && near(s[2], 2.5f) && near(s[3], 4));

  const std::vector<PathEntry> turn = {at(0, 0, 0), at(3, 0, 4), at(3, 0, 9)};
  pathDistances(turn.data(), 3, s);
  report("b1. a 3-4-5 step then 5 m along z: 0, 5, 10", s.size() == 3 && near(s[0], 0) && near(s[1], 5) && near(s[2], 10));

  const std::vector<PathEntry> bumpy = {at(0, 0, 0), at(0, -0.3f, 2), at(0, 0.2f, 4)};
  pathDistances(bumpy.data(), 3, s);
  report("c1. height changes do not count: 0, 2, 4", s.size() == 3 && near(s[1], 2) && near(s[2], 4));

  const std::vector<PathEntry> stopped = {at(1, 0, 1), at(1, 0, 1), at(1, 0, 1), at(1, 0, 3)};
  pathDistances(stopped.data(), 4, s);
  report("d1. standing still adds nothing: 0, 0, 0, 2", s.size() == 4 && near(s[1], 0) && near(s[2], 0) && near(s[3], 2));

  const std::vector<PathEntry> back = {at(0, 0, 0), at(0, 0, 2), at(0, 0, 1)};
  pathDistances(back.data(), 3, s);
  report("e1. moving back still adds distance travelled: 0, 2, 3", s.size() == 3 && near(s[1], 2) && near(s[2], 3));

  pathDistances(straight.data(), 1, s);
  report("f1. one entry: just 0", s.size() == 1 && s[0] == 0.0f);
  s.assign(5, 7.0f);
  pathDistances(nullptr, 0, s);
  report("f2. no entries: empty (old values cleared)", s.empty());

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
