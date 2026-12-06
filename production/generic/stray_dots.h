#ifndef POINTWALK_GENERIC_STRAY_DOTS_H
#define POINTWALK_GENERIC_STRAY_DOTS_H

// Host only: dots with almost nothing around them (lidar noise, thin returns).

#include <algorithm>   // sort, lower_bound
#include <cstdint>
#include <thread>
#include <utility>
#include <vector>
#include "dotgrid.h"   // dotCell, dotCellKey
#include "point.h"     // Point

const float strayRadius = 0.2f;       // metres
const int strayMinNeighbours = 6;     // a dot with fewer other dots than this within strayRadius is a stray

// stray[i] = 1 if dot i has fewer than minNeighbours other dots within radius (metres), else 0.
// A dot too far out for the grid is a stray. Returns how many strays.
inline size_t findStrayDots(const std::vector<Point>& pts, float radius, int minNeighbours,
                            std::vector<char>& stray, int threads = 8) {
  const size_t n = pts.size();
  stray.assign(n, 0);
  if (n == 0 || !(radius > 0.0f) || minNeighbours <= 0) return 0;

  // Every dot, sorted by cell (cells of side radius).
  std::vector<std::pair<uint64_t, uint32_t>> sorted;
  sorted.reserve(n);
  for (size_t i = 0; i < n; i++) {
    int cell[3];
    if (dotCell(pts[i], radius, cell)) sorted.push_back({dotCellKey(cell[0], cell[1], cell[2]), static_cast<uint32_t>(i)});
  }
  std::sort(sorted.begin(), sorted.end());

  const float radius2 = radius * radius;
  if (threads < 1) threads = 1;
  std::vector<size_t> found(threads, 0);
  auto work = [&](int t) {
    for (size_t i = n * t / threads; i < n * (t + 1) / threads; i++) {
      int cell[3];
      int neighbours = 0;
      if (dotCell(pts[i], radius, cell)) {
        for (int dy = -1; dy <= 1 && neighbours < minNeighbours; dy++) {
          for (int dz = -1; dz <= 1 && neighbours < minNeighbours; dz++) {
            // The three cells along x are one run of the sorted list.
            const uint64_t lo = dotCellKey(cell[0] - 1, cell[1] + dy, cell[2] + dz);
            const uint64_t hi = dotCellKey(cell[0] + 1, cell[1] + dy, cell[2] + dz);
            auto it = std::lower_bound(sorted.begin(), sorted.end(), std::make_pair(lo, static_cast<uint32_t>(0)));
            for (; it != sorted.end() && it->first <= hi && neighbours < minNeighbours; ++it) {
              if (it->second == i) continue;
              const Point& q = pts[it->second];
              const float dx = q.x - pts[i].x, ddy = q.y - pts[i].y, ddz = q.z - pts[i].z;
              neighbours += dx * dx + ddy * ddy + ddz * ddz <= radius2;
            }
          }
        }
      }
      if (neighbours >= minNeighbours) continue;   // enough around it: stop counting early
      stray[i] = 1;
      found[t]++;
    }
  };
  std::vector<std::thread> pool;
  for (int t = 1; t < threads; t++) pool.emplace_back(work, t);
  work(0);
  for (std::thread& th : pool) th.join();

  size_t total = 0;
  for (size_t c : found) total += c;
  return total;
}

#endif
