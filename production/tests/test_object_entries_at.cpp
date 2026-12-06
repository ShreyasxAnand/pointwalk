// CPU test: objectEntriesAt: per track, the entry shown at a clock time (-1: not present);
// a track with a fixed entry shows that entry at every time.

#include <cstdio>
#include <vector>
#include "../generic/worldstate.h"   // objectEntriesAt

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

PathEntry entry(int frame, double time) {
  PathEntry e = PathEntry();
  e.frame = frame;
  e.time = time;
  for (int i = 0; i < 3; i++) e.boxToWorld.R[i][i] = 1.0f;
  return e;
}

// Track 0: a car seen at 0.0, 0.1, 0.2 s. Track 1: a pedestrian seen at 0.1, 0.2, 0.3 s.
ObjectSet sample() {
  ObjectSet set;
  set.shapes.resize(2);
  set.shapes[0].type = objectVehicle;
  set.shapes[1].type = objectPedestrian;
  set.tracks.resize(2);
  set.tracks[0].shape = 0;
  set.tracks[0].entries = {entry(0, 0.0), entry(1, 0.1), entry(2, 0.2)};
  set.tracks[1].shape = 1;
  set.tracks[1].entries = {entry(1, 0.1), entry(2, 0.2), entry(3, 0.3)};
  return set;
}

int main() {
  const ObjectSet set = sample();
  const std::vector<int> none(2, -1);
  std::vector<int> got;

  objectEntriesAt(set, none, 0.0, got);
  report("a1. clock 0.0: car at entry 0, pedestrian not present", got == std::vector<int>({0, -1}));
  objectEntriesAt(set, none, 0.16, got);
  report("a2. clock 0.16: both at their entry for 0.2", got == std::vector<int>({2, 1}));
  objectEntriesAt(set, none, 0.3, got);
  report("a3. clock 0.3: car gone, pedestrian at its last entry", got == std::vector<int>({-1, 2}));

  const std::vector<int> fixed = {1, -1};
  objectEntriesAt(set, fixed, 15.0, got);
  report("b1. clock 15.0: the fixed car stays at entry 1, the pedestrian is gone", got == std::vector<int>({1, -1}));

  objectEntriesAt(ObjectSet(), std::vector<int>(), 0.1, got);
  report("c1. no tracks gives no entries", got.empty());

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
