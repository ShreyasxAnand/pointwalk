#ifndef PANO_H
#define PANO_H

#include <cmath>   // atan2f, sqrtf, floorf
#include <vector>
#include "camera.h"   // Camera: only R and t are used for the 360 picture
#include "point.h"    // Point
#include "../production_1eb4124/generic/geometry.h"   // panoMinDistance, sensorToPano

// Step 4: the wrap-around (360 degree) picture. Which box does a dot land in,
// and how far away is it? Plain C++, no CUDA in here, so it can be tested on
// this machine with g++.

// HD in front of a function tells the CUDA compiler "build this for the CPU and
// the GPU". Under plain g++, HD means nothing. (Same macro as in pack.h.)
#ifndef HD
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
#endif

// THE LAYOUT of a picture W boxes wide and H boxes tall
//
//   Columns say how far you have turned:
//     left edge  (column 0)    directly behind you, reached by turning left
//     middle     (column W/2)  straight ahead
//     right edge (column W)    directly behind you, reached by turning right
//                              (the same direction as column 0: the picture wraps)
//
//   Rows say how far you have tilted:
//     top row    (row 0)       straight up
//     middle     (row H/2)     level
//     bottom     (row H)       straight down
//
//   The number stored in a box is the straight-line distance to the dot.

// panoMinDistance and sensorToPano live in production/generic/geometry.h
// (moved there unchanged, step 8), so the CPU version below and the GPU
// kernel in production/generic/kernels.cuh use the identical rule.

// panoDepthCPU: draw the whole scene as a 360 depth picture, on the CPU.
// This is the slow, obviously-right version the GPU kernel gets compared with.
//
// INPUTS
//   pts        the dots, in world coordinates
//   cam        where the sensor stands and which way it faces. Only cam.R and
//              cam.t are used (world -> sensor, the same three lines as in
//              depthKernel). The lens numbers fx, fy, cx, cy do not apply here.
//   W, H       the picture's size in boxes
//
// OUTPUT
//   depth      W * H numbers, one per box, row after row. The caller has
//              already filled it with 1e30 ("really far"). A box that no dot
//              lands in must still say 1e30 afterwards.
//
// THE JOBS, in order, for each dot
//   1. world -> sensor (R and t)
//   2. sensorToPano -> column, row, distance
//   3. decimal column and row -> whole box numbers
//   4. box numbers -> position in the long list
//   5. keep the smaller distance
//
// DECIDE BEFORE YOU WRITE (these are the places where it can go wrong)
//   a. A dot directly behind can give u = W exactly. There is no column W.
//      Column W and column 0 are the same direction.
//   b. A dot straight down gives v = H exactly. There is no row H.
//   c. A dot sitting exactly on the sensor has distance 0 and no direction.
//      DECIDED: skip every dot nearer than panoMinDistance.
inline void panoDepthCPU(const std::vector<Point>& pts, const Camera& cam,
                         int W, int H, std::vector<float>& depth)
{
  for (const auto& pt : pts) {
    float x, y, z;
    float u, v, distance;
    worldToSensor(pt.x, pt.y, pt.z, cam, x, y, z);
    sensorToPano(x, y, z, W, H, u, v, distance);
    if (distance < panoMinDistance) continue;   // too close to be real: skip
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
