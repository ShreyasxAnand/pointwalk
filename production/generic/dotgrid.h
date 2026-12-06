#ifndef POINTWALK_GENERIC_DOTGRID_H
#define POINTWALK_GENERIC_DOTGRID_H

// Host only: a grid of cubic cells over dots, for finding the dots near a dot.

#include <cmath>     // floorf
#include <cstdint>
#include "point.h"   // Point

const int dotCellLimit = 1 << 20;   // cell numbers must stay inside +-this on every axis

// The cell (side cellSize, metres) holding p. False if p is too far out for the grid.
inline bool dotCell(const Point& p, float cellSize, int cell[3]) {
  cell[0] = static_cast<int>(floorf(p.x / cellSize));
  cell[1] = static_cast<int>(floorf(p.y / cellSize));
  cell[2] = static_cast<int>(floorf(p.z / cellSize));
  for (int a = 0; a < 3; a++)
    if (cell[a] <= -dotCellLimit + 1 || cell[a] >= dotCellLimit - 1) return false;
  return true;
}

// One number per cell, ordered so that the cells along x are neighbours in a sorted list.
inline uint64_t dotCellKey(int ix, int iy, int iz) {
  return (static_cast<uint64_t>(iy + dotCellLimit) << 42) | (static_cast<uint64_t>(iz + dotCellLimit) << 21) |
         static_cast<uint64_t>(ix + dotCellLimit);
}

#endif
