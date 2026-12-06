// A point-cloud file -> the same cloud without its stray dots: those with almost no dot near them (host only).
// Usage: drop_strays <point-cloud file> <output file> [<radius, m> <neighbours needed>]

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "generic/pointcloud.h"   // readPointCloud, writePointCloud
#include "generic/stray_dots.h"   // findStrayDots, strayRadius, strayMinNeighbours

int main(int argc, char** argv) {
  if (argc != 3 && argc != 5) {
    fprintf(stderr, "usage: %s <point-cloud file> <output file> [<radius, m> <neighbours needed>]\n", argv[0]);
    return 1;
  }
  const float radius = argc == 5 ? static_cast<float>(atof(argv[3])) : strayRadius;
  const int minNeighbours = argc == 5 ? atoi(argv[4]) : strayMinNeighbours;
  if (!(radius > 0.0f) || minNeighbours < 1) {
    fprintf(stderr, "%s: the radius must be above 0 and the neighbours needed at least 1\n", argv[0]);
    return 1;
  }
  const auto start = std::chrono::steady_clock::now();
  std::vector<Point> pts;
  std::vector<Color> colors;
  if (!readPointCloud(argv[1], pts, colors)) return 1;
  std::vector<char> stray;
  const size_t strays = findStrayDots(pts, radius, minNeighbours, stray);
  const double findMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  const size_t before = pts.size();
  size_t kept = 0;
  for (size_t i = 0; i < before; i++) {
    if (stray[i]) continue;
    pts[kept] = pts[i];
    colors[kept] = colors[i];
    kept++;
  }
  pts.resize(kept);
  colors.resize(kept);
  printf("stray dots (fewer than %d other dots within %g m): %zu of %zu removed (%.2f%%), %zu kept\n",
         minNeighbours, radius, strays, before, before ? 100.0 * strays / before : 0.0, kept);
  printf("time: %.0f ms reading and finding\n", findMs);
  if (!writePointCloud(argv[2], pts, colors)) return 1;
  printf("wrote %s\n", argv[2]);
  return 0;
}
