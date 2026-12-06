// CPU test: cellOf, a world dot -> the index of its HeightGrid cell (iz * nx + ix), or -1 outside.

#include <cstdio>
#include "../generic/geometry.h"   // HeightGrid, cellOf
#include "../generic/point.h"      // Point

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, with both numbers on a FAIL, and count the failures.
void report(const char* name, int got, int expected) {
  bool ok = got == expected;
  printf("%s  %s", ok ? "PASS" : "FAIL", name);
  if (!ok) printf("  (got %d, expected %d)", got, expected);
  printf("\n");
  if (!ok) failures++;
}

int main() {
  // 4 x 3 cells of 0.5 m: x from -2 to 0, z from 10 to 11.5. Every number is exact in a float.
  HeightGrid grid;
  grid.x0 = -2.0f;
  grid.z0 = 10.0f;
  grid.cellSize = 0.5f;
  grid.nx = 4;
  grid.nz = 3;

  report("the grid's corner is cell 0", cellOf(grid, Point{-2.0f, 0.0f, 10.0f}), 0);
  report("inside cell 0", cellOf(grid, Point{-1.75f, 0.0f, 10.25f}), 0);
  report("y does not matter (high)", cellOf(grid, Point{-1.75f, -100.0f, 10.25f}), 0);
  report("y does not matter (low)", cellOf(grid, Point{-1.75f, 100.0f, 10.25f}), 0);

  report("on an x border: the higher cell", cellOf(grid, Point{-1.5f, 0.0f, 10.25f}), 1);
  report("on a z border: the higher cell", cellOf(grid, Point{-1.75f, 0.0f, 10.5f}), 4);
  report("ix 2, iz 1", cellOf(grid, Point{-0.75f, 0.0f, 10.75f}), 6);
  report("the last cell", cellOf(grid, Point{-0.25f, 0.0f, 11.25f}), 11);

  // Just below x0 or z0 the division gives a small negative number, which must not become cell 0.
  report("just left of the grid: outside", cellOf(grid, Point{-2.001f, 0.0f, 10.25f}), -1);
  report("just before the grid: outside", cellOf(grid, Point{-1.75f, 0.0f, 9.999f}), -1);
  report("far left: outside", cellOf(grid, Point{-50.0f, 0.0f, 10.25f}), -1);

  // The far edges belong to no cell.
  report("on the far x edge: outside", cellOf(grid, Point{0.0f, 0.0f, 10.25f}), -1);
  report("on the far z edge: outside", cellOf(grid, Point{-1.75f, 0.0f, 11.5f}), -1);
  report("past the far x edge: outside, not the next row", cellOf(grid, Point{0.25f, 0.0f, 10.25f}), -1);
  report("past the far z edge: outside", cellOf(grid, Point{-1.75f, 0.0f, 30.0f}), -1);

  printf("\n%d checks failed\n", failures);
  return failures == 0 ? 0 : 1;
}
