#ifndef POINTWALK_GENERIC_GROUNDFILE_H
#define POINTWALK_GENERIC_GROUNDFILE_H

// Ground file, little-endian: "PWGROUND1" (no '\0'), float x0, z0, cellSize, int nx, nz, float floorY,
// then nx * nz float heights and nx * nz Colors. Both functions print path and reason on failure.

#include <cstdio>
#include <cstring>   // memcmp
#include <vector>
#include "color.h"      // Color
#include "geometry.h"   // HeightGrid

const char groundFileLabel[] = "PWGROUND1";
const size_t groundFileLabelBytes = sizeof(groundFileLabel) - 1;   // 9, without the '\0'
const long long groundFileHeaderBytes = groundFileLabelBytes + 4 * sizeof(float) + 2 * sizeof(int);
const long long groundFileBytesPerCell = sizeof(float) + sizeof(Color);

// Write the ground to path. heights and cellColors must each hold nx * nz entries.
inline bool writeGround(const char* path, const HeightGrid& grid, const std::vector<float>& heights,
                        const std::vector<Color>& cellColors) {
  const size_t numCells = grid.nx > 0 && grid.nz > 0 ? static_cast<size_t>(grid.nx) * grid.nz : 0;
  if (numCells == 0 || heights.size() != numCells || cellColors.size() != numCells) {
    fprintf(stderr, "%s: grid %d x %d but %zu heights and %zu colours, need one of each per cell\n",
            path, grid.nx, grid.nz, heights.size(), cellColors.size());
    return false;
  }
  FILE* f = fopen(path, "wb");
  if (!f) {
    fprintf(stderr, "%s: cannot open for writing\n", path);
    return false;
  }
  bool ok = fwrite(groundFileLabel, 1, groundFileLabelBytes, f) == groundFileLabelBytes
         && fwrite(&grid.x0, sizeof(float), 1, f) == 1 && fwrite(&grid.z0, sizeof(float), 1, f) == 1
         && fwrite(&grid.cellSize, sizeof(float), 1, f) == 1
         && fwrite(&grid.nx, sizeof(int), 1, f) == 1 && fwrite(&grid.nz, sizeof(int), 1, f) == 1
         && fwrite(&grid.floorY, sizeof(float), 1, f) == 1
         && fwrite(heights.data(), sizeof(float), numCells, f) == numCells
         && fwrite(cellColors.data(), sizeof(Color), numCells, f) == numCells;
  if (fclose(f) != 0) ok = false;
  if (!ok) fprintf(stderr, "%s: write failed\n", path);
  return ok;
}

// Read path; checks label, grid and file size first. On failure heights and cellColors are left empty.
inline bool readGround(const char* path, HeightGrid& grid, std::vector<float>& heights,
                       std::vector<Color>& cellColors) {
  heights.clear();
  cellColors.clear();
  FILE* f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "%s: cannot open for reading\n", path);
    return false;
  }
  long long fileBytes = -1;
  if (fseek(f, 0, SEEK_END) == 0) fileBytes = static_cast<long long>(ftell(f));
  if (fileBytes < 0 || fseek(f, 0, SEEK_SET) != 0) {
    fprintf(stderr, "%s: cannot find the file's size\n", path);
    fclose(f);
    return false;
  }
  char label[groundFileLabelBytes];
  HeightGrid g = {};
  const bool header = fread(label, 1, groundFileLabelBytes, f) == groundFileLabelBytes
                   && fread(&g.x0, sizeof(float), 1, f) == 1 && fread(&g.z0, sizeof(float), 1, f) == 1
                   && fread(&g.cellSize, sizeof(float), 1, f) == 1
                   && fread(&g.nx, sizeof(int), 1, f) == 1 && fread(&g.nz, sizeof(int), 1, f) == 1
                   && fread(&g.floorY, sizeof(float), 1, f) == 1;
  if (!header || memcmp(label, groundFileLabel, groundFileLabelBytes) != 0) {
    fprintf(stderr, "%s: not a ground file (no \"%s\" at the start)\n", path, groundFileLabel);
    fclose(f);
    return false;
  }
  const long long numCells = g.nx > 0 && g.nz > 0 ? static_cast<long long>(g.nx) * g.nz : 0;
  if (numCells == 0 || !(g.cellSize > 0.0f) ||
      fileBytes != groundFileHeaderBytes + numCells * groundFileBytesPerCell) {
    fprintf(stderr, "%s: grid %d x %d cells of %g m does not match the file's %lld bytes\n",
            path, g.nx, g.nz, g.cellSize, fileBytes);
    fclose(f);
    return false;
  }
  heights.resize(numCells);
  cellColors.resize(numCells);
  const bool ok = fread(heights.data(), sizeof(float), numCells, f) == static_cast<size_t>(numCells)
               && fread(cellColors.data(), sizeof(Color), numCells, f) == static_cast<size_t>(numCells);
  fclose(f);
  if (!ok) {
    fprintf(stderr, "%s: read failed\n", path);
    heights.clear();
    cellColors.clear();
    return false;
  }
  grid = g;
  return true;
}

#endif
