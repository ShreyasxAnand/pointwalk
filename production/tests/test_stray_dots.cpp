// CPU test: findStrayDots: a dot with fewer than minNeighbours other dots within the radius is a stray.
// Hand cases, then 30,000 random dots against a check of every pair.

#include <cstdio>
#include <vector>
#include "../generic/stray_dots.h"   // findStrayDots, strayRadius, strayMinNeighbours

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

int main() {
  // ---- a. hand cases: radius 0.2 m, 3 neighbours needed ----
  {
    // Four dots within 10 cm of each other, and one dot 5 m away.
    std::vector<Point> pts = {{0, 0, 0}, {0.1f, 0, 0}, {0, 0.1f, 0}, {0, 0, 0.1f}, {5, 0, 0}};
    std::vector<char> stray;
    const size_t n = findStrayDots(pts, 0.2f, 3, stray);
    report("a1. four dots close together are kept; the dot 5 m away is a stray; 1 found",
           stray.size() == 5 && !stray[0] && !stray[1] && !stray[2] && !stray[3] && stray[4] && n == 1);
  }
  {
    std::vector<Point> pts = {{0, 0, 0}, {0.1f, 0, 0}, {0, 0.1f, 0}};
    std::vector<char> stray;
    const size_t n = findStrayDots(pts, 0.2f, 3, stray);
    report("a2. three dots close together have 2 neighbours each: all strays", n == 3 && stray[0] && stray[1] && stray[2]);
    report("a3. the same three with 2 neighbours needed: none is a stray", findStrayDots(pts, 0.2f, 2, stray) == 0 && !stray[0]);
  }
  {
    // Dot 0 has three neighbours at 0.15 m, in three neighbouring cells; each of those has only dot 0 in reach.
    std::vector<Point> pts = {{0.01f, 0.01f, 0.01f}, {-0.14f, 0.01f, 0.01f}, {0.01f, -0.14f, 0.01f}, {0.01f, 0.01f, -0.14f}};
    std::vector<char> stray;
    findStrayDots(pts, 0.2f, 3, stray);
    report("a4. neighbours in other cells are counted: the middle dot is kept", !stray[0]);
    report("a4. the outer dots, more than 0.2 m from each other, are strays", stray[1] && stray[2] && stray[3]);
  }
  {
    std::vector<Point> pts = {{0, 0, 0}, {0.25f, 0, 0}, {0, 0.25f, 0}, {0, 0, 0.25f}};
    std::vector<char> stray;
    report("a5. neighbours at 0.25 m are out of reach: all four are strays", findStrayDots(pts, 0.2f, 3, stray) == 4);
  }
  {
    std::vector<Point> pts = {{-80.0f, 2, -300}, {-80.0f, 2, -300}, {-80.0f, 2, -300}, {-80.0f, 2, -300}};
    std::vector<char> stray;
    report("a6. four dots at the same place, negative coordinates: each has 3 neighbours, none is a stray",
           findStrayDots(pts, 0.2f, 3, stray) == 0);
  }
  {
    std::vector<Point> none;
    std::vector<char> stray = {1, 1};
    report("a7. no dots: 0 strays, empty list", findStrayDots(none, 0.2f, 3, stray) == 0 && stray.empty());
    std::vector<Point> one = {{1, 1, 1}};
    report("a8. one dot alone is a stray", findStrayDots(one, 0.2f, 3, stray) == 1 && stray.size() == 1 && stray[0]);
    report("a9. with 0 neighbours needed nothing is a stray", findStrayDots(one, 0.2f, 0, stray) == 0 && !stray[0]);
  }

  // ---- b. 30,000 random dots: a dense slab and a thin cloud around it, against every pair ----
  const int N = 30000;
  std::vector<Point> pts(N);
  unsigned int seed = 13579u;
  auto next = [&seed]() { seed = seed * 1664525u + 1013904223u; return (seed >> 8) * (1.0f / 16777216.0f); };
  for (int i = 0; i < N; i++) {
    if (i % 3 == 0) pts[i] = Point{-10.0f + 20.0f * next(), -8.0f + 6.0f * next(), 20.0f + 20.0f * next()};   // thin
    else pts[i] = Point{-10.0f + 20.0f * next(), 0.05f * next(), 20.0f + 20.0f * next()};                      // slab
  }
  const float r2 = strayRadius * strayRadius;
  std::vector<char> want(N);
  size_t wantStrays = 0;
  for (int i = 0; i < N; i++) {
    int neighbours = 0;
    for (int j = 0; j < N; j++) {
      if (j == i) continue;
      const float dx = pts[j].x - pts[i].x, dy = pts[j].y - pts[i].y, dz = pts[j].z - pts[i].z;
      neighbours += dx * dx + dy * dy + dz * dz <= r2;
    }
    want[i] = neighbours < strayMinNeighbours;
    wantStrays += want[i];
  }
  std::vector<char> one, eight;
  const size_t strayOne = findStrayDots(pts, strayRadius, strayMinNeighbours, one, 1);
  const size_t strayEight = findStrayDots(pts, strayRadius, strayMinNeighbours, eight, 8);
  int differOne = 0, differEight = 0;
  for (int i = 0; i < N; i++) {
    differOne += one[i] != want[i];
    differEight += eight[i] != want[i];
  }
  printf("      radius %g m, %d neighbours needed: every-pair check finds %zu strays of %d\n", strayRadius, strayMinNeighbours, wantStrays, N);
  printf("      1 thread: %d of %d differ, %zu strays; 8 threads: %d of %d differ, %zu strays\n",
         differOne, N, strayOne, differEight, N, strayEight);
  report("b. 30,000 random dots: the same strays as checking every pair, with 1 thread and with 8",
         differOne == 0 && differEight == 0 && strayOne == wantStrays && strayEight == wantStrays &&
         wantStrays > 100 && wantStrays < static_cast<size_t>(N) - 100);

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
