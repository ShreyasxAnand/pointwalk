#ifndef POINTWALK_GENERIC_GROUND_H
#define POINTWALK_GENERIC_GROUND_H

// Ground heights from a filled height grid: clean the cells, fill the holes, list the quads. Host only.

#include <algorithm>   // sort, min, max, nth_element
#include <cmath>       // floor, fabs
#include <cstdio>
#include <vector>
#include "color.h"      // Color
#include "geometry.h"   // HeightGrid, Packed, heightAt, hasGround, heightGridNone
#include "point.h"      // Point

struct GroundSettings {
  float strayDrop = 0.3f;         // metres under the median of its neighbours: a stray dot, not ground
  int lowRadius = 15;             // cells: how far to look for the local lowest ground
  float groundTolerance = 0.3f;   // metres above the local lowest that still counts as ground
  float averageBand = 0.1f;       // metres above a cell's lowest dot: the dots averaged into its height and colour
  int colorRounds = 10;           // cells: how far a photo colour spreads into cells that have only lidar grey
  int holeRounds = 15;            // each round fills empty cells one cell further in from a hole's rim
  int smoothRounds = 3;           // passes of the 3 x 3 average over the heights
  float smoothStep = 0.05f;       // metres: a neighbour further than this in height is across an edge, left out
};

// How many cells have ground after each stage.
struct GroundCounts {
  long long filled = 0, afterStrays = 0, afterGroundTest = 0, afterHoles = 0, afterIslands = 0;
  long long photoColored = 0, colorSpread = 0;   // ground cells coloured by their own photo dots; by neighbours
  float roughnessBefore = -1.0f, roughnessAfter = -1.0f;   // groundRoughness before and after smoothing
};

inline long long countGround(const std::vector<float>& heights) {
  long long n = 0;
  for (float h : heights) n += hasGround(h);
  return n;
}

// A grid of cellSize cells covering every dot in x and z, with floorY 1 m under the lowest dot.
// False, with a message, if there are no dots or the grid would have more than maxCells cells.
inline bool gridOverCloud(const std::vector<Point>& pts, float cellSize, long long maxCells, HeightGrid& grid) {
  if (pts.empty() || !(cellSize > 0.0f)) {
    fprintf(stderr, "gridOverCloud: %zu dots, cell size %g: need at least 1 dot and a size above 0\n",
            pts.size(), cellSize);
    return false;
  }
  float minX = pts[0].x, maxX = pts[0].x, minZ = pts[0].z, maxZ = pts[0].z, maxY = pts[0].y;
  for (const Point& p : pts) {
    minX = std::min(minX, p.x); maxX = std::max(maxX, p.x);
    minZ = std::min(minZ, p.z); maxZ = std::max(maxZ, p.z);
    maxY = std::max(maxY, p.y);
  }
  const double nx = std::floor((static_cast<double>(maxX) - minX) / cellSize) + 2;   // +2: room for rounding at the far edge
  const double nz = std::floor((static_cast<double>(maxZ) - minZ) / cellSize) + 2;
  if (!(nx * nz <= static_cast<double>(maxCells))) {
    fprintf(stderr, "gridOverCloud: x %g to %g, z %g to %g at %g m is %.0f x %.0f cells, more than %lld\n",
            minX, maxX, minZ, maxZ, cellSize, nx, nz, maxCells);
    return false;
  }
  grid.x0 = minX;
  grid.z0 = minZ;
  grid.cellSize = cellSize;
  grid.nx = static_cast<int>(nx);
  grid.nz = static_cast<int>(nz);
  grid.floorY = maxY + 1.0f;
  return true;
}

// Stage 1: each filled cell's height and its winning dot's colour; heightGridNone and black elsewhere.
inline void heightsFromCells(const std::vector<Packed>& cells, const std::vector<Color>& colors, float emptyDepth,
                             std::vector<float>& heights, std::vector<Color>& cellColors) {
  heights.assign(cells.size(), heightGridNone);
  cellColors.assign(cells.size(), Color{0, 0, 0});
  for (size_t k = 0; k < cells.size(); k++) {
    if (unpackDepth(cells[k]) >= emptyDepth) continue;
    heights[k] = unpackDepth(cells[k]);
    cellColors[k] = colors[unpackIndex(cells[k])];
  }
}

// Stage 2: empty every cell more than strayDrop under the median of the filled cells among its
// 24 neighbours. A cell with fewer than 3 filled neighbours is kept.
inline std::vector<float> dropStrays(const std::vector<float>& heights, const HeightGrid& grid, float strayDrop) {
  std::vector<float> out(heights);
  for (int iz = 0; iz < grid.nz; iz++) {
    for (int ix = 0; ix < grid.nx; ix++) {
      const float h = heights[iz * grid.nx + ix];
      if (!hasGround(h)) continue;
      float around[24];
      int n = 0;
      for (int dz = -2; dz <= 2; dz++)
        for (int dx = -2; dx <= 2; dx++) {
          if (dx == 0 && dz == 0) continue;
          const float v = heightAt(heights.data(), grid, ix + dx, iz + dz);
          if (hasGround(v)) around[n++] = v;
        }
      if (n < 3) continue;
      std::sort(around, around + n);
      if (h < around[n / 2] - strayDrop) out[iz * grid.nx + ix] = heightGridNone;
    }
  }
  return out;
}

// The lowest filled height within radius cells along x (alongX) or along z; heightGridNone if none.
inline std::vector<float> lowestAlong(const std::vector<float>& heights, const HeightGrid& grid, int radius, bool alongX) {
  std::vector<float> out(heights.size(), heightGridNone);
  for (int iz = 0; iz < grid.nz; iz++) {
    for (int ix = 0; ix < grid.nx; ix++) {
      float low = heightGridNone;
      for (int d = -radius; d <= radius; d++) {
        const float v = alongX ? heightAt(heights.data(), grid, ix + d, iz) : heightAt(heights.data(), grid, ix, iz + d);
        if (hasGround(v) && (!hasGround(low) || v < low)) low = v;
      }
      out[iz * grid.nx + ix] = low;
    }
  }
  return out;
}

// Stage 3: empty every cell more than groundTolerance above the lowest filled cell in the square
// of lowRadius cells around it (a car, a bush, a wall top).
inline std::vector<float> keepGround(const std::vector<float>& heights, const HeightGrid& grid,
                                     int lowRadius, float groundTolerance) {
  const std::vector<float> low = lowestAlong(lowestAlong(heights, grid, lowRadius, true), grid, lowRadius, false);
  std::vector<float> out(heights);
  for (size_t k = 0; k < heights.size(); k++)
    if (hasGround(heights[k]) && heights[k] > low[k] + groundTolerance) out[k] = heightGridNone;
  return out;
}

// A dot no photo coloured carries a pure grey (r = g = b) made from its lidar intensity.
inline bool isPlainGrey(Color c) { return c.r == c.g && c.g == c.b; }

// Stage 4: each ground cell becomes the mean height of its dots that lie within band above its lowest
// dot, and the mean colour of those of them a photo coloured (of all of them, if none): fromPhoto says which.
inline void averageNearLowest(const std::vector<Point>& pts, const std::vector<Color>& colors, const HeightGrid& grid,
                              float band, std::vector<float>& heights, std::vector<Color>& cellColors,
                              std::vector<char>& fromPhoto) {
  const size_t numCells = heights.size();
  std::vector<double> sumHeight(numCells, 0.0);
  std::vector<unsigned int> count(numCells, 0), photoCount(numCells, 0);
  std::vector<unsigned int> sum(3 * numCells, 0), photoSum(3 * numCells, 0);   // r, g, b per cell
  for (size_t i = 0; i < pts.size(); i++) {
    const int cell = cellOf(grid, pts[i]);
    if (cell < 0 || !hasGround(heights[cell])) continue;
    const float above = grid.floorY - pts[i].y;
    if (!(above >= heights[cell] && above <= heights[cell] + band)) continue;
    sumHeight[cell] += above;
    count[cell]++;
    std::vector<unsigned int>& into = isPlainGrey(colors[i]) ? sum : photoSum;
    into[3 * cell] += colors[i].r; into[3 * cell + 1] += colors[i].g; into[3 * cell + 2] += colors[i].b;
    if (!isPlainGrey(colors[i])) photoCount[cell]++;
  }
  fromPhoto.assign(numCells, 0);
  for (size_t k = 0; k < numCells; k++) {
    if (count[k] == 0) continue;
    heights[k] = static_cast<float>(sumHeight[k] / count[k]);
    fromPhoto[k] = photoCount[k] > 0;
    const unsigned int* from = fromPhoto[k] ? &photoSum[3 * k] : &sum[3 * k];
    const unsigned int n = fromPhoto[k] ? photoCount[k] : count[k] - photoCount[k];
    cellColors[k] = Color{(unsigned char)(from[0] / n), (unsigned char)(from[1] / n), (unsigned char)(from[2] / n)};
  }
}

// Ground cells with no photo colour take the mean colour of their neighbours that have one, round
// after round outward from the photo-coloured cells, for rounds rounds. Cells not reached keep their grey.
inline void spreadPhotoColors(const std::vector<float>& heights, const HeightGrid& grid, int rounds,
                              std::vector<Color>& cellColors, std::vector<char>& fromPhoto) {
  std::vector<int> waiting;
  for (int k = 0; k < (int)heights.size(); k++)
    if (hasGround(heights[k]) && !fromPhoto[k]) waiting.push_back(k);
  for (int round = 0; round < rounds && !waiting.empty(); round++) {
    std::vector<int> stillWaiting, reached;
    std::vector<Color> reachedColors;
    for (int k : waiting) {
      const int ix = k % grid.nx, iz = k / grid.nx;
      int r = 0, g = 0, b = 0, n = 0;
      for (int dz = -1; dz <= 1; dz++)
        for (int dx = -1; dx <= 1; dx++) {
          const int cx = ix + dx, cz = iz + dz;
          if (cx < 0 || cx >= grid.nx || cz < 0 || cz >= grid.nz || !fromPhoto[cz * grid.nx + cx]) continue;
          const Color c = cellColors[cz * grid.nx + cx];
          r += c.r; g += c.g; b += c.b; n++;
        }
      if (n == 0) { stillWaiting.push_back(k); continue; }
      reached.push_back(k);
      reachedColors.push_back(Color{(unsigned char)(r / n), (unsigned char)(g / n), (unsigned char)(b / n)});
    }
    if (reached.empty()) break;
    for (size_t i = 0; i < reached.size(); i++) {
      cellColors[reached[i]] = reachedColors[i];
      fromPhoto[reached[i]] = 1;
    }
    waiting.swap(stillWaiting);
  }
}

// Stage 5, one round: an empty cell with at least 3 filled cells among its 8 neighbours gets the
// mean of their heights and colours.
inline void fillHolesOnce(std::vector<float>& heights, std::vector<Color>& cellColors, const HeightGrid& grid) {
  const std::vector<float> before(heights);
  const std::vector<Color> colorsBefore(cellColors);
  for (int iz = 0; iz < grid.nz; iz++) {
    for (int ix = 0; ix < grid.nx; ix++) {
      const int k = iz * grid.nx + ix;
      if (hasGround(before[k])) continue;
      float sum = 0.0f;
      int r = 0, g = 0, b = 0, n = 0;
      for (int dz = -1; dz <= 1; dz++)
        for (int dx = -1; dx <= 1; dx++) {
          const float v = heightAt(before.data(), grid, ix + dx, iz + dz);
          if (!hasGround(v)) continue;
          const Color c = colorsBefore[(iz + dz) * grid.nx + ix + dx];
          sum += v; r += c.r; g += c.g; b += c.b; n++;
        }
      if (n < 3) continue;
      heights[k] = sum / n;
      cellColors[k] = Color{(unsigned char)(r / n), (unsigned char)(g / n), (unsigned char)(b / n)};
    }
  }
}

// Stage 6: keep only the largest piece of ground whose cells touch side to side; islands away
// from it (far roofs, lone patches) are emptied.
inline void keepLargestPiece(std::vector<float>& heights, const HeightGrid& grid) {
  std::vector<int> piece(heights.size(), -1);   // which piece each ground cell belongs to
  std::vector<int> stack;
  int best = -1, pieces = 0;
  long long bestSize = 0;
  for (int start = 0; start < (int)heights.size(); start++) {
    if (!hasGround(heights[start]) || piece[start] >= 0) continue;
    long long size = 0;
    piece[start] = pieces;
    stack.push_back(start);
    while (!stack.empty()) {
      const int k = stack.back();
      stack.pop_back();
      size++;
      const int ix = k % grid.nx, iz = k / grid.nx;
      const int next[4] = {ix > 0 ? k - 1 : -1, ix + 1 < grid.nx ? k + 1 : -1,
                           iz > 0 ? k - grid.nx : -1, iz + 1 < grid.nz ? k + grid.nx : -1};
      for (int m : next) {
        if (m < 0 || !hasGround(heights[m]) || piece[m] >= 0) continue;
        piece[m] = pieces;
        stack.push_back(m);
      }
    }
    if (size > bestSize) { bestSize = size; best = pieces; }
    pieces++;
  }
  for (size_t k = 0; k < heights.size(); k++)
    if (piece[k] != best) heights[k] = heightGridNone;
}

// Stage 7, one round: each ground cell becomes the mean of itself and those of its 8 neighbours
// whose height is within maxStep of its own, so noise is evened out and a curb stays a step.
inline void smoothGroundOnce(std::vector<float>& heights, const HeightGrid& grid, float maxStep) {
  const std::vector<float> before(heights);
  for (int iz = 0; iz < grid.nz; iz++) {
    for (int ix = 0; ix < grid.nx; ix++) {
      const float h = before[iz * grid.nx + ix];
      if (!hasGround(h)) continue;
      float sum = 0.0f;
      int n = 0;
      for (int dz = -1; dz <= 1; dz++)
        for (int dx = -1; dx <= 1; dx++) {
          const float v = heightAt(before.data(), grid, ix + dx, iz + dz);
          if (!hasGround(v) || std::fabs(v - h) > maxStep) continue;
          sum += v;
          n++;
        }
      heights[iz * grid.nx + ix] = sum / n;
    }
  }
}

// How bumpy the ground is: the median height difference (metres) between ground cells that are
// neighbours along x or z. -1 if no two ground cells are neighbours.
inline float groundRoughness(const std::vector<float>& heights, const HeightGrid& grid) {
  std::vector<float> steps;
  for (int iz = 0; iz < grid.nz; iz++)
    for (int ix = 0; ix < grid.nx; ix++) {
      const float h = heights[iz * grid.nx + ix];
      if (!hasGround(h)) continue;
      const float alongX = heightAt(heights.data(), grid, ix + 1, iz), alongZ = heightAt(heights.data(), grid, ix, iz + 1);
      if (hasGround(alongX)) steps.push_back(std::fabs(alongX - h));
      if (hasGround(alongZ)) steps.push_back(std::fabs(alongZ - h));
    }
  if (steps.empty()) return -1.0f;
  std::nth_element(steps.begin(), steps.begin() + steps.size() / 2, steps.end());
  return steps[steps.size() / 2];
}

// All seven stages: the dots and their filled cells (from fillHeightGridGPU) -> ground heights and colours per cell.
inline void groundFromCells(const std::vector<Point>& pts, const std::vector<Color>& colors,
                            const std::vector<Packed>& cells, float emptyDepth,
                            const HeightGrid& grid, const GroundSettings& settings,
                            std::vector<float>& heights, std::vector<Color>& cellColors, GroundCounts& counts) {
  heightsFromCells(cells, colors, emptyDepth, heights, cellColors);
  counts.filled = countGround(heights);
  heights = dropStrays(heights, grid, settings.strayDrop);
  counts.afterStrays = countGround(heights);
  heights = keepGround(heights, grid, settings.lowRadius, settings.groundTolerance);
  counts.afterGroundTest = countGround(heights);
  std::vector<char> fromPhoto;
  averageNearLowest(pts, colors, grid, settings.averageBand, heights, cellColors, fromPhoto);
  for (char f : fromPhoto) counts.photoColored += f;
  spreadPhotoColors(heights, grid, settings.colorRounds, cellColors, fromPhoto);
  for (char f : fromPhoto) counts.colorSpread += f;
  counts.colorSpread -= counts.photoColored;
  for (int round = 0; round < settings.holeRounds; round++) fillHolesOnce(heights, cellColors, grid);
  counts.afterHoles = countGround(heights);
  keepLargestPiece(heights, grid);
  counts.afterIslands = countGround(heights);
  counts.roughnessBefore = groundRoughness(heights, grid);
  for (int round = 0; round < settings.smoothRounds; round++) smoothGroundOnce(heights, grid, settings.smoothStep);
  counts.roughnessAfter = groundRoughness(heights, grid);
}

// Which dots stay in the cloud once the ground is its own layer.
struct GroundDotSettings {
  float band = 0.1f;         // metres above the ground: dots this low are the ground's, always left out
  float looseBand = 0.35f;   // dots this low are left out too, unless something tall stands near them
  float tallHeight = 0.5f;   // metres above the ground: a dot this high makes its cell "tall"
  int tallReach = 3;         // cells around a tall cell that count as near it
};

// The dots that are not the ground's. Left out: dots under the ground or within band above it, and
// dots within looseBand above it with no tall cell near (road noise). Dots with no ground under them stay.
inline size_t dotsOffGround(const std::vector<Point>& pts, const std::vector<Color>& colors,
                            const std::vector<float>& heights, const HeightGrid& grid,
                            const GroundDotSettings& settings,
                            std::vector<Point>& keptPts, std::vector<Color>& keptColors) {
  // Height above the ground per dot (-1: no ground under it), and which cells hold something tall.
  std::vector<float> above(pts.size(), -1.0f);
  std::vector<char> hasGroundUnder(pts.size(), 0), tall(heights.size(), 0);
  for (size_t i = 0; i < pts.size(); i++) {
    float groundY;
    if (!groundYAt(heights.data(), grid, pts[i].x, pts[i].z, groundY)) continue;
    hasGroundUnder[i] = 1;
    above[i] = groundY - pts[i].y;
    if (above[i] >= settings.tallHeight) tall[cellOf(grid, pts[i])] = 1;
  }
  std::vector<char> nearTall(heights.size(), 0);
  for (int iz = 0; iz < grid.nz; iz++)
    for (int ix = 0; ix < grid.nx; ix++) {
      if (!tall[iz * grid.nx + ix]) continue;
      for (int dz = -settings.tallReach; dz <= settings.tallReach; dz++)
        for (int dx = -settings.tallReach; dx <= settings.tallReach; dx++) {
          const int cx = ix + dx, cz = iz + dz;
          if (cx >= 0 && cx < grid.nx && cz >= 0 && cz < grid.nz) nearTall[cz * grid.nx + cx] = 1;
        }
    }

  keptPts.clear();
  keptColors.clear();
  for (size_t i = 0; i < pts.size(); i++) {
    if (hasGroundUnder[i]) {
      if (above[i] <= settings.band) continue;
      if (above[i] <= settings.looseBand && !nearTall[cellOf(grid, pts[i])]) continue;
    }
    keptPts.push_back(pts[i]);
    keptColors.push_back(colors[i]);
  }
  return pts.size() - keptPts.size();
}

// The quads to draw: the cell index of every cell whose three higher neighbours and itself all have ground.
inline std::vector<int> groundQuads(const std::vector<float>& heights, const HeightGrid& grid) {
  std::vector<int> quads;
  for (int iz = 0; iz + 1 < grid.nz; iz++)
    for (int ix = 0; ix + 1 < grid.nx; ix++) {
      const int k = iz * grid.nx + ix;
      if (hasGround(heights[k]) && hasGround(heights[k + 1]) &&
          hasGround(heights[k + grid.nx]) && hasGround(heights[k + grid.nx + 1])) quads.push_back(k);
    }
  return quads;
}

#endif
