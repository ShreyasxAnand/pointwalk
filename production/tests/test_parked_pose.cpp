// CPU test: pathMedianEntry (the entry nearest the median box centre) and fixedEntries (per track:
// that entry for a parked path, -1 for any other).

#include <cstdio>
#include <vector>
#include "../generic/worldstate.h"   // pathMedianEntry, fixedEntries

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check with what was returned, and count the failures.
void expect(const char* name, int got, int want) {
  printf("%s  %s (got %d, want %d)\n", got == want ? "PASS" : "FAIL", name, got, want);
  if (got != want) failures++;
}

// A path with one entry per centre (world, metres), 0.1 s apart, boxes not turned.
std::vector<PathEntry> pathThrough(const std::vector<Point>& centres) {
  std::vector<PathEntry> entries(centres.size());
  for (size_t i = 0; i < centres.size(); i++) {
    PathEntry e = PathEntry();
    e.frame = static_cast<int>(i);
    e.time = 0.1 * static_cast<double>(i);
    for (int a = 0; a < 3; a++) e.boxToWorld.R[a][a] = 1.0f;
    e.boxToWorld.t[0] = centres[i].x;
    e.boxToWorld.t[1] = centres[i].y;
    e.boxToWorld.t[2] = centres[i].z;
    entries[i] = e;
  }
  return entries;
}

int medianEntry(const std::vector<Point>& centres) {
  const std::vector<PathEntry> path = pathThrough(centres);
  return pathMedianEntry(path.data(), static_cast<int>(path.size()));
}

int main() {
  // ---- a. pathMedianEntry ----
  expect("a1. no entries: -1", pathMedianEntry(nullptr, 0), -1);
  expect("a2. one entry: entry 0", medianEntry({{5, 1, 9}}), 0);
  expect("a3. centres at x 10.0, 10.4, 10.1: the median is 10.1, entry 2",
         medianEntry({{10.0f, 0, 0}, {10.4f, 0, 0}, {10.1f, 0, 0}}), 2);
  expect("a4. one centre far off (x 10, 10.1, 50, 10.2, 10.3): the median is 10.2, entry 3",
         medianEntry({{10.0f, 0, 0}, {10.1f, 0, 0}, {50.0f, 0, 0}, {10.2f, 0, 0}, {10.3f, 0, 0}}), 3);
  // Median per axis: x 2, y 2, z 2. No entry is there; (2, 2, 3) is the nearest, 1 m away.
  expect("a5. the median is taken per axis: median centre (2, 2, 2), nearest entry (2, 2, 3) is entry 3",
         medianEntry({{0, 2, 2}, {2, 0, 2}, {4, 4, 0}, {2, 2, 3}, {5, 5, 5}}), 3);
  // Four entries: the median is the mean of the two middle values, x 1.5. Entries 1 and 2 are equally near.
  expect("a6. an even count, two entries equally near the median: the earlier one, entry 1",
         medianEntry({{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {3, 0, 0}}), 1);
  expect("a7. every centre the same: entry 0", medianEntry({{7, 7, 7}, {7, 7, 7}, {7, 7, 7}}), 0);

  // ---- b. fixedEntries ----
  ObjectSet set;
  set.shapes.resize(4);
  set.shapes[0].type = objectVehicle;
  set.shapes[1].type = objectVehicle;
  set.shapes[2].type = objectPedestrian;
  set.shapes[3].type = objectSign;
  set.tracks.resize(5);
  set.tracks[0].shape = 0;   // a parked vehicle
  set.tracks[0].entries = pathThrough({{10.0f, 0, 0}, {10.4f, 0, 0}, {10.1f, 0, 0}});
  set.tracks[1].shape = 1;   // a vehicle that drives 6 m
  set.tracks[1].entries = pathThrough({{0, 0, 0}, {0, 0, 3}, {0, 0, 6}});
  set.tracks[2].shape = 2;   // a pedestrian standing still
  set.tracks[2].entries = pathThrough({{3, 0, 3}, {3, 0, 3}});
  set.tracks[3].shape = 3;   // a sign
  set.tracks[3].entries = pathThrough({{8, -2, 8}, {8, -2, 8.1f}, {8, -2, 8.05f}});
  set.tracks[4].shape = 0;   // a vehicle track with no entries
  const std::vector<int> fixed = fixedEntries(set);
  expect("b1. one number per track", static_cast<int>(fixed.size()), 5);
  if (fixed.size() == 5) {
    expect("b2. the parked vehicle is fixed at its median entry, 2", fixed[0], 2);
    expect("b3. the driving vehicle is not fixed", fixed[1], -1);
    expect("b4. the standing pedestrian is not fixed", fixed[2], -1);
    expect("b5. the sign is fixed at its median entry, 2", fixed[3], 2);
    expect("b6. the track with no entries is not fixed", fixed[4], -1);
  }
  expect("b7. a set with no tracks gives no numbers", static_cast<int>(fixedEntries(ObjectSet()).size()), 0);

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
