// GPU test: fillHeightGridKernel vs the same fill on the CPU, bit for bit:
// hand cases, then 1,000,000 dots on two grids.

#include <cstdio>
#include <vector>
#include "../generic/kernels.cuh"   // fillHeightGridKernel
#include "../generic/launch.cuh"    // fillHeightGridGPU, heightGridEmpty

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

const Packed emptyCell = packDepthIndex(heightGridEmpty, 0);

// CPU version of fillHeightGridKernel: every dot, the lowest per cell wins.
std::vector<Packed> fillCPU(const std::vector<Point>& pts, const HeightGrid& grid) {
  std::vector<Packed> cells(static_cast<size_t>(grid.nx) * grid.nz, emptyCell);
  for (size_t i = 0; i < pts.size(); i++) {
    const int cell = cellOf(grid, pts[i]);
    if (cell < 0) continue;
    const float above = grid.floorY - pts[i].y;
    if (!(above > 0.0f)) continue;
    const Packed glued = packDepthIndex(above, (unsigned int)i);
    if (glued < cells[cell]) cells[cell] = glued;
  }
  return cells;
}

int countFilled(const std::vector<Packed>& cells) {
  int n = 0;
  for (Packed c : cells) n += c != emptyCell;
  return n;
}

// 4 x 3 cells of 0.5 m: x from -2 to 0, z from 10 to 11.5; floor at y = 10.
HeightGrid handGrid() {
  HeightGrid grid;
  grid.x0 = -2.0f;
  grid.z0 = 10.0f;
  grid.cellSize = 0.5f;
  grid.nx = 4;
  grid.nz = 3;
  grid.floorY = 10.0f;
  return grid;
}

// Fill the hand grid on the GPU.
std::vector<Packed> handCells(const std::vector<Point>& pts) {
  std::vector<Packed> cells;
  if (!fillHeightGridGPU(pts, handGrid(), cells)) cells.assign(12, 0);
  return cells;
}

int main() {
  // ---- a. Hand cases ----
  {
    std::vector<Packed> c = handCells({{-1.75f, 2.0f, 10.25f}});
    report("a1. one dot at y 2: cell 0 holds (8 m above the floor, dot 0)", c[0] == packDepthIndex(8.0f, 0));
    report("a1. and no other cell is filled", countFilled(c) == 1);
  }
  {
    std::vector<Packed> c = handCells({{-0.75f, -3.0f, 10.75f}});
    report("a2. a dot at negative y (-3): cell 6 holds (13 m, dot 0)", c[6] == packDepthIndex(13.0f, 0));
  }
  {
    // Pavement at y 2, a branch 4 m above it at y -2, same cell.
    std::vector<Packed> lowFirst = handCells({{-1.75f, 2.0f, 10.25f}, {-1.75f, -2.0f, 10.25f}});
    std::vector<Packed> lowLast = handCells({{-1.75f, -2.0f, 10.25f}, {-1.75f, 2.0f, 10.25f}});
    report("a3. pavement then branch in one cell: the pavement wins", lowFirst[0] == packDepthIndex(8.0f, 0));
    report("a3. branch then pavement in one cell: the pavement wins", lowLast[0] == packDepthIndex(8.0f, 1));
    report("a3. and only that cell is filled", countFilled(lowFirst) == 1 && countFilled(lowLast) == 1);
  }
  {
    std::vector<Packed> c = handCells({{-1.6f, 2.0f, 10.1f}, {-1.9f, 2.0f, 10.4f}});
    report("a4. two dots at the same y in one cell: the smaller dot number wins", c[0] == packDepthIndex(8.0f, 0));
  }
  {
    std::vector<Packed> c = handCells({{-2.001f, 2.0f, 10.25f}, {0.25f, 2.0f, 10.25f}, {-1.75f, 2.0f, 30.0f}});
    report("a5. three dots outside the grid: no cell is filled", countFilled(c) == 0);
  }
  {
    // Dot 1 is exactly on the floor, dot 2 under it; both would beat dot 0 if kept.
    std::vector<Packed> c = handCells({{-1.75f, 2.0f, 10.25f}, {-1.75f, 10.0f, 10.25f}, {-1.75f, 11.0f, 10.25f}});
    report("a6. dots on the floor and under it are skipped: cell 0 keeps dot 0", c[0] == packDepthIndex(8.0f, 0));
  }
  {
    std::vector<Packed> c = handCells({{-1.75f, 2.0f, 10.25f}, {-1.25f, 1.0f, 10.25f}, {-0.25f, 0.5f, 11.25f}});
    report("a7. three dots in three cells: each cell holds its own dot",
           c[0] == packDepthIndex(8.0f, 0) && c[1] == packDepthIndex(9.0f, 1) &&
           c[11] == packDepthIndex(9.5f, 2) && countFilled(c) == 3);
  }

  // ---- b. 1,000,000 dots, two grids, GPU vs CPU ----
  const int N = 1000000;
  std::vector<Point> pts(N);
  unsigned int seed = 12345u;
  auto next = [&seed]() { seed = seed * 1664525u + 1013904223u; return (seed >> 8) * (1.0f / 16777216.0f); };
  for (int i = 0; i < N; i++)
    pts[i] = Point{-60.0f + 120.0f * next(), -6.0f + 9.0f * next(), -60.0f + 120.0f * next()};

  struct GridCase { const char* name; float cellSize; int n; };
  const GridCase grids[2] = {{"200 x 200 cells of 0.5 m", 0.5f, 200}, {"1000 x 1000 cells of 0.1 m", 0.1f, 1000}};
  for (const GridCase& g : grids) {
    // The grid covers -50..50 of the dots' -60..60; the floor at y 2.5 is above the lowest dots (y up to 3).
    HeightGrid grid;
    grid.x0 = -50.0f;
    grid.z0 = -50.0f;
    grid.cellSize = g.cellSize;
    grid.nx = g.n;
    grid.nz = g.n;
    grid.floorY = 2.5f;

    std::vector<Packed> gpuCells;
    const bool ran = fillHeightGridGPU(pts, grid, gpuCells);
    const std::vector<Packed> cpuCells = fillCPU(pts, grid);
    int differ = 0;
    if (ran)
      for (size_t k = 0; k < cpuCells.size(); k++) differ += gpuCells[k] != cpuCells[k];
    printf("      %s: %d of %zu cells hold a dot\n", g.name, countFilled(cpuCells), cpuCells.size());
    printf("      GPU vs CPU: %d of %zu cells differ\n", differ, cpuCells.size());
    char name[160];
    snprintf(name, sizeof name, "b. %s: GPU cells equal the CPU's bit for bit", g.name);
    report(name, ran && differ == 0 && countFilled(cpuCells) > 0);
  }

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
