// CPU test: pathEntryAt: the path entry nearest in time, and -1 outside the path's time span.

#include <cstdio>
#include <vector>
#include "../generic/worldstate.h"   // pathEntryAt, PathEntry

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check with what was returned, and count the failures.
void expect(const char* name, int got, int want) {
  printf("%s  %s (got %d, want %d)\n", got == want ? "PASS" : "FAIL", name, got, want);
  if (got != want) failures++;
}

// A path with one entry per time; frames and poses are not looked at by pathEntryAt.
std::vector<PathEntry> pathAt(const std::vector<double>& times) {
  std::vector<PathEntry> entries(times.size());
  for (size_t i = 0; i < times.size(); i++) {
    entries[i] = PathEntry();
    entries[i].frame = static_cast<int>(i);
    entries[i].time = times[i];
  }
  return entries;
}

int main() {
  // Entries at 1.0, 1.1, 1.2 and, after a gap where the object was not seen, 1.6 seconds.
  const std::vector<PathEntry> path = pathAt({1.0, 1.1, 1.2, 1.6});
  const PathEntry* p = path.data();
  const int n = static_cast<int>(path.size());

  // ---- a. on an entry ----
  expect("a1. time 1.0, the first entry's time: entry 0", pathEntryAt(p, n, 1.0), 0);
  expect("a2. time 1.1: entry 1", pathEntryAt(p, n, 1.1), 1);
  expect("a3. time 1.6, the last entry's time: entry 3", pathEntryAt(p, n, 1.6), 3);

  // ---- b. between two entries: the nearer one ----
  expect("b1. time 1.04: entry 0", pathEntryAt(p, n, 1.04), 0);
  expect("b2. time 1.06: entry 1", pathEntryAt(p, n, 1.06), 1);
  expect("b3. time 1.19: entry 2", pathEntryAt(p, n, 1.19), 2);
  expect("b4. time 1.3, in the gap, nearer 1.2: entry 2", pathEntryAt(p, n, 1.3), 2);
  expect("b5. time 1.5, in the gap, nearer 1.6: entry 3", pathEntryAt(p, n, 1.5), 3);

  // ---- c. a tie goes to the earlier entry (times chosen so the halfway point is exact) ----
  {
    const std::vector<PathEntry> exact = pathAt({2.0, 2.5, 4.5});
    expect("c1. entries at 2.0 and 2.5, time 2.25: entry 0", pathEntryAt(exact.data(), 3, 2.25), 0);
    expect("c2. entries at 2.5 and 4.5, time 3.5: entry 1", pathEntryAt(exact.data(), 3, 3.5), 1);
  }

  // ---- d. outside the path's time span: -1 ----
  expect("d1. time 0.999, before the first entry: -1", pathEntryAt(p, n, 0.999), -1);
  expect("d2. time 1.601, after the last entry: -1", pathEntryAt(p, n, 1.601), -1);
  expect("d3. time 0: -1", pathEntryAt(p, n, 0.0), -1);
  expect("d4. time 100: -1", pathEntryAt(p, n, 100.0), -1);

  // ---- e. short paths ----
  expect("e1. no entries: -1", pathEntryAt(nullptr, 0, 1.0), -1);
  {
    const std::vector<PathEntry> one = pathAt({3.0});
    expect("e2. one entry at 3.0, time 3.0: entry 0", pathEntryAt(one.data(), 1, 3.0), 0);
    expect("e3. one entry at 3.0, time 2.9: -1", pathEntryAt(one.data(), 1, 2.9), -1);
    expect("e4. one entry at 3.0, time 3.1: -1", pathEntryAt(one.data(), 1, 3.1), -1);
  }

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
