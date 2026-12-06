#ifndef POINTWALK_GENERIC_BORROW_COLOR_H
#define POINTWALK_GENERIC_BORROW_COLOR_H

// Host only: dots no photo coloured take the colour of a photo-coloured dot right next to them.

#include <algorithm>   // sort, lower_bound
#include <cstdint>
#include <thread>
#include <utility>
#include <vector>
#include "color.h"     // Color
#include "dotgrid.h"   // dotCell, dotCellKey
#include "point.h"     // Point

const float borrowColorRadius = 0.05f;   // metres

// A dot no photo coloured has its lidar brightness in all three channels.
inline bool isGrey(Color c) { return c.r == c.g && c.g == c.b; }

// Each grey dot takes the colour of the nearest dot that was not grey, if one is within radius (metres); the
// smaller dot number on a tie. Borrowed colours are not passed on. Returns how many dots changed.
inline size_t borrowColors(const std::vector<Point>& pts, std::vector<Color>& colors, float radius, int threads = 8) {
  const size_t n = pts.size();
  if (n == 0 || colors.size() != n || !(radius > 0.0f)) return 0;
  // The coloured dots, sorted by cell (cells of side radius), then by dot number.
  std::vector<std::pair<uint64_t, uint32_t>> sources;
  for (size_t i = 0; i < n; i++) {
    int cell[3];
    if (isGrey(colors[i]) || !dotCell(pts[i], radius, cell)) continue;
    sources.push_back({dotCellKey(cell[0], cell[1], cell[2]), static_cast<uint32_t>(i)});
  }
  if (sources.empty()) return 0;
  std::sort(sources.begin(), sources.end());

  std::vector<Color> out = colors;
  const float radius2 = radius * radius;
  if (threads < 1) threads = 1;
  std::vector<size_t> changed(threads, 0);
  auto work = [&](int t) {
    for (size_t i = n * t / threads; i < n * (t + 1) / threads; i++) {
      int cell[3];
      if (!isGrey(colors[i]) || !dotCell(pts[i], radius, cell)) continue;
      bool found = false;
      float bestD2 = 0.0f;
      uint32_t best = 0;
      for (int dy = -1; dy <= 1; dy++) {
        for (int dz = -1; dz <= 1; dz++) {
          // The three cells along x are one run of the sorted list.
          const uint64_t lo = dotCellKey(cell[0] - 1, cell[1] + dy, cell[2] + dz);
          const uint64_t hi = dotCellKey(cell[0] + 1, cell[1] + dy, cell[2] + dz);
          auto it = std::lower_bound(sources.begin(), sources.end(), std::make_pair(lo, static_cast<uint32_t>(0)));
          for (; it != sources.end() && it->first <= hi; ++it) {
            const Point& q = pts[it->second];
            const float dx = q.x - pts[i].x, ddy = q.y - pts[i].y, ddz = q.z - pts[i].z;
            const float d2 = dx * dx + ddy * ddy + ddz * ddz;
            if (d2 > radius2) continue;
            if (!found || d2 < bestD2 || (d2 == bestD2 && it->second < best)) {
              found = true;
              bestD2 = d2;
              best = it->second;
            }
          }
        }
      }
      if (!found) continue;
      out[i] = colors[best];
      changed[t]++;
    }
  };
  std::vector<std::thread> pool;
  for (int t = 1; t < threads; t++) pool.emplace_back(work, t);
  work(0);
  for (std::thread& th : pool) th.join();

  colors.swap(out);
  size_t total = 0;
  for (size_t c : changed) total += c;
  return total;
}

#endif
