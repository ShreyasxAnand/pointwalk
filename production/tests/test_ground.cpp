// CPU test: ground.h, filled height-grid cells -> cleaned ground heights, colours and quads.

#include <cmath>
#include <cstdio>
#include <vector>
#include "../generic/ground.h"       // gridOverCloud, groundFromCells, groundQuads and the stages
#include "../generic/groundfile.h"   // writeGround, readGround

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

const float emptyDepth = 1e30f;
const int n = 100;   // the test grid: 100 x 100 cells of 0.1 m

HeightGrid testGrid() {
  HeightGrid grid;
  grid.x0 = 0.0f;
  grid.z0 = 0.0f;
  grid.cellSize = 0.1f;
  grid.nx = n;
  grid.nz = n;
  grid.floorY = 10.0f;
  return grid;
}

// The fill on the CPU: the lowest dot of each cell.
std::vector<Packed> fillCPU(const std::vector<Point>& pts, const HeightGrid& grid) {
  std::vector<Packed> cells(static_cast<size_t>(grid.nx) * grid.nz, packDepthIndex(emptyDepth, 0));
  for (size_t i = 0; i < pts.size(); i++) {
    const int cell = cellOf(grid, pts[i]);
    const float above = grid.floorY - pts[i].y;
    if (cell < 0 || !(above > 0.0f)) continue;
    const Packed glued = packDepthIndex(above, (unsigned int)i);
    if (glued < cells[cell]) cells[cell] = glued;
  }
  return cells;
}

// One dot at the centre of every cell that has a height (heightGridNone: no dot). Dot k is cell k's.
std::vector<Point> dotsFrom(const std::vector<float>& heights) {
  const HeightGrid grid = testGrid();
  std::vector<Point> pts(heights.size());
  for (int k = 0; k < n * n; k++) {
    float x, y, z;
    groundPoint(grid, k % n, k / n, heights[k], x, y, z);
    pts[k] = hasGround(heights[k]) ? Point{x, y, z} : Point{-100.0f, 0.0f, -100.0f};   // outside the grid
  }
  return pts;
}

// Run every stage on one dot per cell with these colours.
std::vector<float> cleanColored(const std::vector<float>& in, const std::vector<Color>& colors,
                                std::vector<Color>& cellColors, GroundCounts& counts) {
  const std::vector<Point> pts = dotsFrom(in);
  std::vector<float> heights;
  groundFromCells(pts, colors, fillCPU(pts, testGrid()), emptyDepth, testGrid(), GroundSettings(), heights,
                  cellColors, counts);
  return heights;
}

// The same with every dot grey 100.
std::vector<float> clean(const std::vector<float>& in, GroundCounts* countsOut = nullptr) {
  std::vector<Color> cellColors;
  GroundCounts counts;
  const std::vector<float> heights = cleanColored(in, std::vector<Color>(in.size(), Color{100, 100, 100}), cellColors, counts);
  if (countsOut) *countsOut = counts;
  return heights;
}

// How many cells in columns x0..x1 and rows z0..z1 (inclusive) are not within tolerance of want.
int wrongIn(const std::vector<float>& heights, int x0, int x1, int z0, int z1, float want, float tolerance) {
  int wrong = 0;
  for (int iz = z0; iz <= z1; iz++)
    for (int ix = x0; ix <= x1; ix++) {
      const float h = heights[iz * n + ix];
      wrong += !(hasGround(h) && std::fabs(h - want) <= tolerance);
    }
  return wrong;
}

int main() {
  const std::vector<float> flat(n * n, 8.0f);

  // ---- a. gridOverCloud ----
  {
    HeightGrid grid;
    const std::vector<Point> pts = {{-3.0f, 1.0f, 5.0f}, {2.0f, -4.0f, 9.0f}, {0.0f, 1.5f, 7.0f}};
    const bool ok = gridOverCloud(pts, 0.5f, 1000000, grid);
    report("a1. grid over three dots: corner at the smallest x and z, floor 1 m under the lowest dot",
           ok && grid.x0 == -3.0f && grid.z0 == 5.0f && grid.cellSize == 0.5f && grid.floorY == 2.5f);
    bool allInside = ok;
    for (const Point& p : pts) allInside = allInside && cellOf(grid, p) >= 0;
    report("a1. every dot is inside it", allInside);
    report("a1. and it is no bigger than needed (12 x 10 cells)", ok && grid.nx == 12 && grid.nz == 10);
    HeightGrid unused;
    report("a2. a grid over the cell limit is refused", !gridOverCloud(pts, 0.001f, 1000000, unused));
    report("a3. no dots is refused", !gridOverCloud({}, 0.5f, 1000000, unused));
  }

  // ---- b. The stages on hand-made heights ----
  {
    GroundCounts counts;
    const std::vector<float> h = clean(flat, &counts);
    report("b1. flat ground: every cell stays 8 m (to 0.01 mm)", wrongIn(h, 0, n - 1, 0, n - 1, 8.0f, 1e-5f) == 0);
    report("b1. and the counts are 10000 at every stage", counts.filled == 10000 && counts.afterStrays == 10000 &&
           counts.afterGroundTest == 10000 && counts.afterHoles == 10000 && counts.afterIslands == 10000);
  }
  {
    // One cell 2 m under the ground (a reflection).
    std::vector<float> in(flat);
    in[50 * n + 50] = 6.0f;
    GroundCounts counts;
    const std::vector<float> h = clean(in, &counts);
    report("b2. one stray cell 2 m under flat ground: dropped as a stray", counts.afterStrays == 9999);
    report("b2. its neighbours are still ground", counts.afterGroundTest == 9999);
    report("b2. and it ends at 8 m (to 0.01 mm)", wrongIn(h, 0, n - 1, 0, n - 1, 8.0f, 1e-5f) == 0);
  }
  {
    // A parked car: 20 x 45 cells whose lowest dots are 0.5 to 1.5 m up, no ground seen under it.
    std::vector<float> in(flat);
    for (int iz = 30; iz < 75; iz++)
      for (int ix = 40; ix < 60; ix++) in[iz * n + ix] = 8.5f + 0.01f * (ix + iz);
    GroundCounts counts;
    const std::vector<float> h = clean(in, &counts);
    report("b3. a car on flat ground: all 900 of its cells are removed", counts.afterGroundTest == 10000 - 900);
    report("b3. and the hole under it is filled at 8 m (to 1 mm)", wrongIn(h, 0, n - 1, 0, n - 1, 8.0f, 0.001f) == 0);
  }
  {
    // A curb: the ground steps up 0.15 m at column 50.
    std::vector<float> in(flat);
    for (int iz = 0; iz < n; iz++)
      for (int ix = 50; ix < n; ix++) in[iz * n + ix] = 8.15f;
    const std::vector<float> h = clean(in);
    report("b4. a 0.15 m curb: the road side is unchanged", wrongIn(h, 0, 49, 0, n - 1, 8.0f, 1e-5f) == 0);
    report("b4. and the sidewalk side is unchanged", wrongIn(h, 50, n - 1, 0, n - 1, 8.15f, 1e-5f) == 0);
  }
  {
    // A 10% slope along x: 1 cm per cell.
    std::vector<float> in(n * n);
    for (int iz = 0; iz < n; iz++)
      for (int ix = 0; ix < n; ix++) in[iz * n + ix] = 5.0f + 0.01f * ix;
    const std::vector<float> h = clean(in);
    bool kept = true, same = true;
    for (int k = 0; k < n * n; k++) kept = kept && hasGround(h[k]);
    for (int iz = 3; iz < n - 3; iz++)
      for (int ix = 3; ix < n - 3; ix++) same = same && std::fabs(h[iz * n + ix] - in[iz * n + ix]) < 1e-5f;
    report("b5. a 10% slope: every cell is kept", kept);
    report("b5. and unchanged away from the rim (to 0.01 mm)", same);
  }
  {
    // Ground only in columns 0..49; the rest was never seen.
    std::vector<float> in(n * n, heightGridNone);
    for (int iz = 0; iz < n; iz++)
      for (int ix = 0; ix < 50; ix++) in[iz * n + ix] = 8.0f;
    const std::vector<float> h = clean(in);
    int beyond = 0;
    for (int iz = 0; iz < n; iz++)
      for (int ix = 50 + GroundSettings().holeRounds; ix < n; ix++) beyond += hasGround(h[iz * n + ix]);
    report("b6. unseen area: the ground grows at most holeRounds cells into it", beyond == 0);
    report("b6. and the seen part is unchanged", wrongIn(h, 0, 49, 0, n - 1, 8.0f, 1e-5f) == 0);
  }
  {
    // A filled hole takes its colour from its rim: left half red 200, right half red 100, hole at the centre.
    std::vector<float> in(flat);
    for (int iz = 45; iz < 55; iz++)
      for (int ix = 45; ix < 55; ix++) in[iz * n + ix] = heightGridNone;
    std::vector<Color> colors(n * n), cellColors;
    for (int k = 0; k < n * n; k++) colors[k] = Color{(unsigned char)(k % n < 50 ? 200 : 100), 7, 9};
    GroundCounts counts;
    cleanColored(in, colors, cellColors, counts);
    bool ok = true;
    for (int iz = 45; iz < 55; iz++)
      for (int ix = 45; ix < 55; ix++) {
        const Color c = cellColors[iz * n + ix];
        ok = ok && c.r >= 100 && c.r <= 200 && c.g == 7 && c.b == 9;
      }
    report("b7. a filled hole's colours lie between its rim's colours", ok && counts.afterHoles == 10000);
    report("b7. far-left hole cell is redder than far-right", cellColors[50 * n + 45].r > cellColors[50 * n + 54].r);
  }

  {
    // Cell (50, 50) has three dots: the lowest at 8.00 m (grey 90), one at 8.06 m (grey 150), a branch at 11 m (white).
    std::vector<Point> pts = dotsFrom(flat);
    std::vector<Color> colors(pts.size(), Color{100, 100, 100});
    const Point lowest = pts[50 * n + 50];
    colors[50 * n + 50] = Color{90, 90, 90};
    pts.push_back(Point{lowest.x, 10.0f - 8.06f, lowest.z});
    colors.push_back(Color{150, 150, 150});
    pts.push_back(Point{lowest.x, 10.0f - 11.0f, lowest.z});
    colors.push_back(Color{255, 255, 255});
    std::vector<float> heights;
    std::vector<Color> cellColors;
    GroundCounts counts;
    GroundSettings noSmoothing;
    noSmoothing.smoothRounds = 0;   // so the averaged cell can be read as it is
    groundFromCells(pts, colors, fillCPU(pts, testGrid()), emptyDepth, testGrid(), noSmoothing, heights,
                    cellColors, counts);
    const float h = heights[50 * n + 50];
    const Color c = cellColors[50 * n + 50];
    printf("      cell (50, 50): height %.4f m, colour %d %d %d\n", h, c.r, c.g, c.b);
    report("b8. dots within 0.1 m above the lowest are averaged: height 8.03 m", std::fabs(h - 8.03f) < 1e-4f);
    report("b8. and colour 120; the branch is left out", c.r == 120 && c.g == 120 && c.b == 120);
  }

  {
    // Brown photo-coloured ground. Cell (50, 50) also has a grey dot; cells (20..29, 20..29) have only grey dots.
    std::vector<Point> pts = dotsFrom(flat);
    std::vector<Color> colors(pts.size(), Color{90, 60, 30});
    for (int iz = 20; iz < 30; iz++)
      for (int ix = 20; ix < 30; ix++) colors[iz * n + ix] = Color{200, 200, 200};
    pts.push_back(pts[50 * n + 50]);
    colors.push_back(Color{200, 200, 200});
    std::vector<float> heights;
    std::vector<Color> cellColors;
    GroundCounts counts;
    groundFromCells(pts, colors, fillCPU(pts, testGrid()), emptyDepth, testGrid(), GroundSettings(), heights,
                    cellColors, counts);
    bool brown = true;
    for (const Color& c : cellColors) brown = brown && c.r == 90 && c.g == 60 && c.b == 30;
    report("b10. a cell with a photo dot and a grey dot takes the photo colour; grey-only cells take their neighbours'", brown);
    report("b10. counts: 9900 cells from their own photo dots, 100 spread", counts.photoColored == 9900 && counts.colorSpread == 100);
  }
  {
    // Ground in columns 0..39 and, across a 4 m gap nobody saw, a 10 x 10 island.
    std::vector<float> in(n * n, heightGridNone);
    for (int iz = 0; iz < n; iz++)
      for (int ix = 0; ix < 40; ix++) in[iz * n + ix] = 8.0f;
    for (int iz = 45; iz < 55; iz++)
      for (int ix = 80; ix < 90; ix++) in[iz * n + ix] = 8.0f;
    GroundCounts counts;
    const std::vector<float> h = clean(in, &counts);
    int island = 0;
    for (int iz = 0; iz < n; iz++)
      for (int ix = 70; ix < n; ix++) island += hasGround(h[iz * n + ix]);
    report("b9. an island across a 4 m gap is removed", island == 0 && counts.afterIslands < counts.afterHoles);
    report("b9. and the large piece is kept", wrongIn(h, 0, 39, 0, n - 1, 8.0f, 1e-5f) == 0);
  }

  // ---- s. Smoothing (on heights directly, no dots) ----
  const HeightGrid grid = testGrid();
  unsigned int seed = 12345u;
  auto next = [&seed]() { seed = seed * 1664525u + 1013904223u; return (seed >> 8) * (1.0f / 16777216.0f); };
  {
    // A flat road with up to 1 cm of noise either way, and a noisy sidewalk 0.15 m higher from column 50.
    std::vector<float> h(n * n);
    for (int k = 0; k < n * n; k++) h[k] = (k % n < 50 ? 8.0f : 8.15f) - 0.01f + 0.02f * next();
    const float before = groundRoughness(h, grid);
    for (int round = 0; round < 3; round++) smoothGroundOnce(h, grid, 0.05f);
    const float after = groundRoughness(h, grid);
    printf("      roughness: %.2f mm before, %.2f mm after 3 rounds\n", before * 1000.0f, after * 1000.0f);
    report("s1. noisy flat ground: 3 rounds cut the roughness to under a fifth", after < 0.2f * before);
    report("s1. the road is 8 m to 5 mm everywhere", wrongIn(h, 0, 49, 0, n - 1, 8.0f, 0.005f) == 0);
    report("s1. the sidewalk is 8.15 m to 5 mm everywhere, right up to the curb", wrongIn(h, 50, n - 1, 0, n - 1, 8.15f, 0.005f) == 0);
  }
  {
    // A 10% slope with no noise: smoothing must leave the inside of it alone.
    std::vector<float> h(n * n);
    for (int k = 0; k < n * n; k++) h[k] = 5.0f + 0.01f * (k % n);
    const std::vector<float> in(h);
    for (int round = 0; round < 3; round++) smoothGroundOnce(h, grid, 0.05f);
    bool same = true;
    for (int iz = 3; iz < n - 3; iz++)
      for (int ix = 3; ix < n - 3; ix++) same = same && std::fabs(h[iz * n + ix] - in[iz * n + ix]) < 1e-5f;
    report("s2. a clean 10% slope is unchanged away from its rim (to 0.01 mm)", same);
  }
  {
    // Empty cells stay empty and are not averaged in.
    std::vector<float> h(n * n, 8.0f);
    for (int k = 0; k < n * n; k += 7) h[k] = heightGridNone;
    const long long before = countGround(h);
    for (int round = 0; round < 3; round++) smoothGroundOnce(h, grid, 0.05f);
    bool ok = countGround(h) == before;
    for (int k = 0; k < n * n; k++) ok = ok && (k % 7 == 0 ? !hasGround(h[k]) : h[k] == 8.0f);
    report("s3. empty cells stay empty; their neighbours stay exactly 8 m", ok);
    report("s4. roughness of a grid with no ground is -1", groundRoughness(std::vector<float>(n * n, heightGridNone), grid) == -1.0f);
  }

  // ---- y. groundYAt ----
  {
    float y = 0.0f;
    report("y1. flat ground at height 8, floor y 10: the ground's y is 2", groundYAt(flat.data(), grid, 5.03f, 4.71f, y) && y == 2.0f);

    std::vector<float> slope(n * n);
    for (int k = 0; k < n * n; k++) slope[k] = 5.0f + 0.01f * (k % n);   // cell centre x = 0.05 + 0.1 * ix
    const bool ok = groundYAt(slope.data(), grid, 3.0f, 5.0f, y);         // 2.95 m past cell 0's centre: height 5.295
    printf("      slope at x = 3.0: y %.5f, expected %.5f\n", y, 10.0f - 5.295f);
    report("y2. on a slope, between cell centres: the slope's own height (to 0.01 mm)", ok && std::fabs(y - (10.0f - 5.295f)) < 1e-5f);
    report("y3. exactly at a cell centre: that cell's height", groundYAt(slope.data(), grid, 0.05f + 0.1f * 20, 5.0f, y) && std::fabs(y - (10.0f - 5.2f)) < 1e-5f);

    y = 123.0f;
    report("y4. off the grid: no ground, y untouched", !groundYAt(flat.data(), grid, -1.0f, 5.0f, y) && !groundYAt(flat.data(), grid, 5.0f, 10.5f, y) && y == 123.0f);
    report("y5. nearer the grid's edge than half a cell: no ground", !groundYAt(flat.data(), grid, 0.02f, 5.0f, y));
    std::vector<float> hole(flat);
    hole[50 * n + 50] = heightGridNone;
    report("y6. next to an empty cell: no ground", !groundYAt(hole.data(), grid, 5.02f, 5.02f, y));
    report("y6. two cells away from it: ground", groundYAt(hole.data(), grid, 5.25f, 5.25f, y) && y == 2.0f);
  }

  // ---- d. dotsOffGround: flat ground at world y 2, with one empty cell at (50, 50) ----
  {
    std::vector<float> h(flat);
    h[50 * n + 50] = heightGridNone;
    const std::vector<Point> pts = {
        {2.0f, 2.0f, 2.0f},     // 0: on the surface
        {2.0f, 1.95f, 2.0f},    // 1: 5 cm above it
        {2.0f, 1.8f, 2.0f},     // 2: 20 cm above it, in the open: road noise
        {2.0f, 2.5f, 2.0f},     // 3: 50 cm under it
        {2.0f, 1.6f, 2.0f},     // 4: 40 cm above it, in the open: above the loose band
        {7.0f, 1.8f, 7.0f},     // 5: 20 cm above it, under dot 6: the foot of something tall
        {7.0f, 1.0f, 7.0f},     // 6: 1 m above it
        {7.25f, 1.8f, 7.0f},    // 7: 20 cm above it, 2 to 3 cells from dot 6: still near it
        {7.55f, 1.8f, 7.0f},    // 8: 20 cm above it, 5 to 6 cells from dot 6: in the open
        {7.0f, 1.95f, 7.0f},    // 9: 5 cm above it, under dot 6: the ground's all the same
        {5.05f, 2.0f, 5.05f},   // 10: at ground height, but in the empty cell
        {-3.0f, 2.0f, 2.0f}};   // 11: at ground height, off the grid
    std::vector<Color> colors(pts.size());
    for (size_t i = 0; i < pts.size(); i++) colors[i] = Color{(unsigned char)(10 * i), 0, 0};
    std::vector<Point> kept;
    std::vector<Color> keptColors;
    const size_t dropped = dotsOffGround(pts, colors, h, grid, GroundDotSettings(), kept, keptColors);
    std::vector<int> keptNumbers;
    for (const Color& c : keptColors) keptNumbers.push_back(c.r / 10);
    printf("      kept dots:");
    for (int k : keptNumbers) printf(" %d", k);
    printf("\n");
    report("d1. left out: on, just above and under the ground (0, 1, 3, 9) and low dots in the open (2, 8)", dropped == 6);
    report("d2. kept, in order: 4 (above the loose band), 5 and 7 (low but near something tall), 6, 10 and 11 (no ground)",
           keptNumbers == std::vector<int>({4, 5, 6, 7, 10, 11}) && kept.size() == 6 && kept[0].y == 1.6f);
  }

  // ---- c. groundQuads ----
  {
    std::vector<float> in(flat);
    report("c1. full grid: (nx - 1) * (nz - 1) quads", groundQuads(in, testGrid()).size() == 99u * 99u);
    in[50 * n + 50] = heightGridNone;
    report("c2. one empty cell removes the 4 quads that touch it", groundQuads(in, testGrid()).size() == 99u * 99u - 4);
    const std::vector<float> none(n * n, heightGridNone);
    report("c3. empty grid: no quads", groundQuads(none, testGrid()).empty());
  }

  // ---- f. The ground file ----
  {
    const char* path = "build/tests/test_ground_file.bin";
    std::vector<float> h(n * n);
    std::vector<Color> c(n * n);
    for (int k = 0; k < n * n; k++) {
      h[k] = k % 11 == 0 ? heightGridNone : 5.0f + 0.001f * k;
      c[k] = Color{(unsigned char)(k % 256), (unsigned char)(k / 7 % 256), (unsigned char)(k / 50 % 256)};
    }
    HeightGrid in = testGrid();
    in.x0 = -12.5f;
    in.floorY = 3.25f;
    HeightGrid out = {};
    std::vector<float> h2;
    std::vector<Color> c2;
    const bool ok = writeGround(path, in, h, c) && readGround(path, out, h2, c2);
    report("f1. write then read: the same grid", ok && out.x0 == in.x0 && out.z0 == in.z0 && out.cellSize == in.cellSize &&
           out.nx == in.nx && out.nz == in.nz && out.floorY == in.floorY);
    report("f1. the same heights and colours, bit for bit", ok && h2.size() == h.size() &&
           memcmp(h2.data(), h.data(), h.size() * sizeof(float)) == 0 &&
           memcmp(c2.data(), c.data(), c.size() * sizeof(Color)) == 0);

    FILE* f = fopen(path, "ab");   // one byte too many
    fputc(0, f);
    fclose(f);
    report("f2. a file of the wrong size is refused, nothing loaded", !readGround(path, out, h2, c2) && h2.empty() && c2.empty());
    f = fopen(path, "wb");
    fputs("PWSCENE1 this is some other file, long enough to hold a header", f);
    fclose(f);
    report("f3. a file with another label is refused", !readGround(path, out, h2, c2));
    report("f4. a missing file is refused", !readGround("build/tests/no_such_ground.bin", out, h2, c2));
    report("f5. heights of the wrong length are not written", !writeGround(path, in, std::vector<float>(5), c));
    remove(path);
  }

  printf("\n%d checks failed\n", failures);
  return failures == 0 ? 0 : 1;
}
