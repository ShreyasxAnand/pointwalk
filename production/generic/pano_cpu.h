#ifndef POINTWALK_GENERIC_PANO_CPU_H
#define POINTWALK_GENERIC_PANO_CPU_H

#include <cmath>   // atan2f, sqrtf, floorf
#include <vector>
#include "point.h"      // Point
#include "geometry.h"   // Transform, applyTransform, panoMinDistance, sensorToPano

// CPU reference for panoDepthKernel: the 360 depth picture, plain C++ (testable with g++).

// Nearest distance (metres) per box of a W x H 360 picture, world dots seen from worldToSensor.
// Caller fills depth (W * H, row by row) with 1e30 first; u = W wraps to column 0, v = H to row H - 1.
inline void panoDepthCPU(const std::vector<Point>& pts, const Transform& worldToSensor,
                         int W, int H, std::vector<float>& depth)
{
  for (const auto& pt : pts) {
    float x, y, z;
    float u, v, distance;
    applyTransform(pt.x, pt.y, pt.z, worldToSensor, x, y, z);
    sensorToPano(x, y, z, W, H, u, v, distance);
    if (distance < panoMinDistance) continue;   // no direction: skip
    int col = static_cast<int>(u);
    int row = static_cast<int>(v);
    if (col == W) col = 0;
    if (row == H) row = H - 1;
    int index = row * W + col;
    if (distance < depth[index]) {
      depth[index] = distance;
    }
  }
}

#endif
