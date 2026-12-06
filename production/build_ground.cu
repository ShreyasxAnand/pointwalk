// Usage: build_ground <point-cloud file> <ground file> [<cloud file for the dots that are not ground>]
// Builds the solid ground under a cloud (lowest dot per 10 cm cell, cleaned and smoothed) and writes it.

#include <chrono>
#include <cstdio>
#include <vector>
#include "generic/color.h"        // Color
#include "generic/geometry.h"     // HeightGrid, Packed
#include "generic/ground.h"       // gridOverCloud, groundFromCells, groundQuads
#include "generic/groundfile.h"   // writeGround
#include "generic/launch.cuh"     // fillHeightGridGPU, heightGridEmpty
#include "generic/point.h"        // Point
#include "generic/pointcloud.h"   // readPointCloud, writePointCloud

const float groundCellSize = 0.1f;          // metres
const long long groundMaxCells = 50000000;  // refuse a cloud so wide its grid would not fit

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) {
    fprintf(stderr, "usage: %s <point-cloud file> <ground file> [<cloud file for the dots that are not ground>]\n", argv[0]);
    return 1;
  }
  std::vector<Point> pts;
  std::vector<Color> colors;
  if (!readPointCloud(argv[1], pts, colors)) return 1;

  auto start = std::chrono::steady_clock::now();
  HeightGrid grid = {};
  std::vector<Packed> cells;
  if (!gridOverCloud(pts, groundCellSize, groundMaxCells, grid)) return 1;
  if (!fillHeightGridGPU(pts, grid, cells)) return 1;
  auto filled = std::chrono::steady_clock::now();

  std::vector<float> heights;
  std::vector<Color> cellColors;
  GroundCounts counts;
  groundFromCells(pts, colors, cells, heightGridEmpty, grid, GroundSettings(), heights, cellColors, counts);
  auto cleaned = std::chrono::steady_clock::now();

  printf("%zu dots; grid %d x %d cells of %g m, corner x %g z %g, floor y %g\n",
         pts.size(), grid.nx, grid.nz, grid.cellSize, grid.x0, grid.z0, grid.floorY);
  printf("cells with ground: %lld filled, %lld after strays, %lld after the ground test, "
         "%lld after hole filling, %lld in the largest piece\n", counts.filled, counts.afterStrays,
         counts.afterGroundTest, counts.afterHoles, counts.afterIslands);
  printf("colour of the %lld ground cells before hole filling: %lld from their own photo-coloured dots, %lld spread "
         "from neighbours, %lld left grey (lidar intensity)\n", counts.afterGroundTest, counts.photoColored,
         counts.colorSpread, counts.afterGroundTest - counts.photoColored - counts.colorSpread);
  printf("roughness (median step between neighbouring cells): %.2f mm before smoothing, %.2f mm after\n",
         counts.roughnessBefore * 1000.0f, counts.roughnessAfter * 1000.0f);
  printf("quads: %zu\n", groundQuads(heights, grid).size());
  printf("fill (GPU, with copies): %.0f ms; cleaning (CPU): %.0f ms\n",
         std::chrono::duration<float, std::milli>(filled - start).count(),
         std::chrono::duration<float, std::milli>(cleaned - filled).count());

  if (!writeGround(argv[2], grid, heights, cellColors)) return 1;
  printf("wrote %s\n", argv[2]);

  if (argc == 4) {
    std::vector<Point> keptPts;
    std::vector<Color> keptColors;
    const GroundDotSettings dotSettings;
    const size_t dropped = dotsOffGround(pts, colors, heights, grid, dotSettings, keptPts, keptColors);
    printf("ground dots (under the ground, within %g m above it, or within %g m with nothing %g m tall within %d cells): "
           "%zu of %zu left out, %zu kept\n", dotSettings.band, dotSettings.looseBand, dotSettings.tallHeight,
           dotSettings.tallReach, dropped, pts.size(), keptPts.size());
    if (!writePointCloud(argv[3], keptPts, keptColors)) return 1;
    printf("wrote %s\n", argv[3]);
  }
  return 0;
}
