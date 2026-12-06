#ifndef POINTWALK_GENERIC_KERNELS_CUH
#define POINTWALK_GENERIC_KERNELS_CUH

#include "geometry.h"   // Transform, CameraModel, Packed and the math
#include "point.h"      // Point
#include "color.h"      // Color

// Every CUDA kernel, each with its own comment. Only .cu files include this.

// ===== Draw the dots from a camera (two passes) =====

// Pass 1, one thread per dot: keep the smallest packed (depth, dot) per pixel, so the nearest wins.
// cam.toCamera is world -> camera. Fill notes (width * height) with packDepthIndex(1e30f, 0) first.
__global__ void colorKernel(const Point* pts, int N, CameraModel cam, Packed* notes) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;

  Point p = pts[i];
  float xc, yc, zc;
  applyTransform(p.x, p.y, p.z, cam.toCamera, xc, yc, zc);
  float u, v;
  if (!cameraToPixel(xc, yc, zc, cam, u, v)) return;         // behind, or nearer than cameraMinDepth
  if (zc < viewerNearDepth) return;                          // too close to the viewer's camera

  int px = (int)floorf(u);
  int py = (int)floorf(v);
  if (px < 0 || px >= cam.width || py < 0 || py >= cam.height) return;

  int idx = py * cam.width + px;
  Packed glued = packDepthIndex(zc, i);
  if (glued >= notes[idx]) return; // early out: not nearer than the stored note
  atomicMin(&notes[idx], glued);
}

// Pass 1 for object dots (box frame), one thread per dot: as colorKernel, through the dot's object
// (objects[dotObjects[i]]); cam gives the lens only. The note's index is firstIndex + dot.
__global__ void objectColorKernel(const Point* boxPoints, const int* dotObjects, const int* dotSteps, int N,
                                  const ObjectOnPicture* objects, CameraModel cam, unsigned int firstIndex,
                                  Packed* notes) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;

  const ObjectOnPicture& object = objects[dotObjects[i]];
  if (!object.present) return;
  if (object.onlyStep >= 0 && dotSteps[i] != object.onlyStep) return;   // another step's dot

  Point p = boxPoints[i];
  float xc, yc, zc;
  applyTransform(p.x, p.y, p.z, object.boxToCamera, xc, yc, zc);
  float u, v;
  if (!cameraToPixel(xc, yc, zc, cam, u, v)) return;         // behind, or nearer than cameraMinDepth
  if (zc < viewerNearDepth) return;                          // too close to the viewer's camera

  int px = (int)floorf(u);
  int py = (int)floorf(v);
  if (px < 0 || px >= cam.width || py < 0 || py >= cam.height) return;

  int idx = py * cam.width + px;
  Packed glued = packDepthIndex(zc, firstIndex + i);
  if (glued >= notes[idx]) return; // early out: not nearer than the stored note
  atomicMin(&notes[idx], glued);
}

// Pass 2, one thread per pixel: paint it the winning dot's colour, black if no dot landed.
__global__ void resolveKernel(const Packed* notes, const Color* colors, int numBoxes, Color* image) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= numBoxes) return;

  Packed note = notes[k];
  if (unpackDepth(note) >= 1e29f) {                 // still 1e30: empty
    image[k] = Color{0, 0, 0};
    return;
  }

  unsigned int dot = unpackIndex(note);
  image[k] = colors[dot];
}

// One thread per pixel, after resolveKernel: a pixel no dot landed on gets the sky's colour for the
// direction its centre looks along. cam.toCamera is world -> camera.
__global__ void skyKernel(const Packed* notes, CameraModel cam, Color* image) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= cam.width * cam.height) return;
  if (unpackDepth(notes[k]) < 1e29f) return;   // a dot is here

  const int px = k % cam.width, py = k / cam.width;
  image[k] = skyColor(pixelUp(px + 0.5f, py + 0.5f, cam));
}

// ===== 360 depth picture =====

// Keep the smaller of *address and val. Works because a positive float's
// bits sort the same way as the int with the same bits.
__device__ void atomicMinFloat(float*address, float val) {
    atomicMin((int*)address, __float_as_int(val));
}

// Nearest distance (metres) per box of a W x H 360 picture, world dots seen from worldToSensor.
// Fill depth (W * H, row by row) with 1e30 first. Dots nearer than panoMinDistance are skipped.
__global__ void panoDepthKernel(const Point* pts, int N, Transform worldToSensor,
                                int W, int H, float* depth) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N) return;
  Point pt = pts[idx];
  float x, y, z;
  float u, v, distance;
  applyTransform(pt.x, pt.y, pt.z, worldToSensor, x, y, z);
  sensorToPano(x, y, z, W, H, u, v, distance);
  if (distance < panoMinDistance) return;   // no direction: skip
  int col = static_cast<int>(u);
  int row = static_cast<int>(v);
  if (col == W) col = 0;
  if (row == H) row = H - 1;
  int index = row * W + col;
  atomicMinFloat(&depth[index], distance);
}

// ===== Range image -> vehicle frame =====

// Range image (H x W, a tilt per row, a turn per column) -> one vehicle-frame dot per box,
// same order. Empty boxes become (0, 0, 0).
__global__ void rangeToVehicleKernel(const float* ranges, int H, int W,
                                     const float* tiltOfRow, const float* turnOfColumn,
                                     Transform mount, Point* points) {
  const int box = blockIdx.x * blockDim.x + threadIdx.x;
  if (box >= H * W) return;                                // extra thread
  const float range = ranges[box];
  if (range <= rangeMinReturn) {
    points[box] = Point{0.0f, 0.0f, 0.0f};
    return;
  }
  const int row = box / W;
  const int col = box % W;
  const float tilt = tiltOfRow[row];
  const float turn = turnOfColumn[col];
  float xs, ys, zs;
  sphericalToSensor(tilt, turn, range, xs, ys, zs);
  float xv, yv, zv;
  applyTransform(xs, ys, zs, mount, xv, yv, zv);
  points[box] = Point{xv, yv, zv};
}

// ===== One transform per dot =====

// One Transform per box, between any two frames. Each t must already be small (origin near the drive):
// at ~15,000 m a float only steps in ~1 mm. Empty boxes become (0, 0, 0).
__global__ void applyTransformsKernel(const Point* inPoints, const float* ranges,
                                      const Transform* transforms, int numBoxes,
                                      Point* outPoints) {
  const int box = blockIdx.x * blockDim.x + threadIdx.x;
  if (box >= numBoxes) return;
  const float range = ranges[box];
  if (range <= rangeMinReturn) {
    outPoints[box] = Point{0.0f, 0.0f, 0.0f};
    return;
  }
  const Point inPoint = inPoints[box];
  const Transform& transform = transforms[box];
  float xo, yo, zo;
  applyTransform(inPoint.x, inPoint.y, inPoint.z, transform, xo, yo, zo);
  outPoints[box] = Point{xo, yo, zo};
}

// ===== Moving objects =====

// Set ranges[box] to rangeMinReturn (no return) for a dot inside any object box grown by
// margin (metres). Pass only moving objects' boxes, vehicle frame. Other entries unchanged.
__global__ void dropInObjectBoxesKernel(const Point* vehiclePoints, float* ranges, int numBoxes,
                                        const ObjectBox* objectBoxes, int numObjectBoxes,
                                        float margin) {
  const int box = blockIdx.x * blockDim.x + threadIdx.x;
  if (box >= numBoxes) return;
  if (ranges[box] <= rangeMinReturn) return;
  const Point vehiclePoint = vehiclePoints[box];
  for (int i = 0; i < numObjectBoxes; ++i) {
    const ObjectBox& objectBox = objectBoxes[i];
    if (insideObjectBox(vehiclePoint.x, vehiclePoint.y, vehiclePoint.z, objectBox, margin)) {
      ranges[box] = rangeMinReturn;
      return;
    }
  }
}

// Per dot: owners[box] = the object number of the box that owns it (objectBoxOfDot) and boxPoints[box] =
// the dot in that box's frame. No return or no owner: -1 and (0, 0, 0). Boxes are in the vehicle frame.
__global__ void objectBoxOfDotsKernel(const Point* vehiclePoints, const float* ranges, int numBoxes,
                                      const ObjectBox* objectBoxes, int numObjectBoxes, float margin,
                                      int* owners, Point* boxPoints) {
  const int box = blockIdx.x * blockDim.x + threadIdx.x;
  if (box >= numBoxes) return;
  owners[box] = -1;
  boxPoints[box] = Point{0.0f, 0.0f, 0.0f};
  if (ranges[box] <= rangeMinReturn) return;
  const Point vehiclePoint = vehiclePoints[box];
  float xb, yb, zb;
  const int index = objectBoxOfDot(vehiclePoint.x, vehiclePoint.y, vehiclePoint.z,
                                   objectBoxes, numObjectBoxes, margin, xb, yb, zb);
  if (index < 0) return;
  owners[box] = objectBoxes[index].object;
  boxPoints[box] = Point{xb, yb, zb};
}

// ===== Camera photos =====

// Give each dot with a return whose pixel is inside this photo that pixel's colour; others unchanged.
// camera.toCamera is vehicle -> camera. One launch per photo: later photos overwrite earlier ones.
__global__ void colorFromPhotoKernel(const Point* vehiclePoints, const float* ranges, int numBoxes,
                                     CameraModel camera, const Color* pixels, Color* colors) {
  const int box = blockIdx.x * blockDim.x + threadIdx.x;
  if (box >= numBoxes) return;
  if (ranges[box] <= rangeMinReturn) return;
  const Point vehiclePoint = vehiclePoints[box];
  float xc, yc, zc;
  applyTransform(vehiclePoint.x, vehiclePoint.y, vehiclePoint.z, camera.toCamera, xc, yc, zc);
  float u, v;
  if (!cameraToPixel(xc, yc, zc, camera, u, v)) return;
  if (u < 0 || u >= camera.width || v < 0 || v >= camera.height) return;
  const int col = static_cast<int>(u);
  const int row = static_cast<int>(v);
  colors[box] = pixels[row * camera.width + col];
}

// ===== Height grid =====

// One thread per dot: each cell keeps the smallest packed (floorY - y, dot), so its lowest dot wins.
// Skips dots outside the grid or not above floorY. Fill cells (nx * nz) with packDepthIndex(1e30f, 0) first.
__global__ void fillHeightGridKernel(const Point* pts, int N, HeightGrid grid, Packed* cells) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;

  Point p = pts[i];
  int cell = cellOf(grid, p);
  if (cell < 0) return;                      // outside the grid

  float above = grid.floorY - p.y;           // metres above the floor, up positive
  if (!(above > 0.0f)) return;               // on the floor or under it: cannot be packed

  Packed glued = packDepthIndex(above, i);
  if (glued >= cells[cell]) return;          // early out: not lower than the stored dot
  atomicMin(&cells[cell], glued);
}

// ===== Ground mesh =====

// One thread per quad (quads[q]: the cell index of its low corner): draws its two triangles into notes as
// packed (depth, firstCellIndex + nearest corner's cell), nearest wins. Run between colorKernel and resolveKernel.
__global__ void groundMeshKernel(const int* quads, int numQuads, const float* heights, HeightGrid grid,
                                 CameraModel cam, unsigned int firstCellIndex, Packed* notes) {
  int q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= numQuads) return;

  const int ix = quads[q] % grid.nx, iz = quads[q] / grid.nx;
  float u[4], v[4], depth[4];
  if (!groundQuadOnPicture(heights, grid, ix, iz, cam, u, v, depth)) return;

  for (int t = 0; t < 2; t++) {
    float tu[3], tv[3], td[3];
    for (int k = 0; k < 3; k++) {
      const int c = groundTriangleCorner(t, k);
      tu[k] = u[c]; tv[k] = v[c]; td[k] = depth[c];
    }
    // The pixels whose centres can be inside: the triangle's box, cut to the picture.
    const int pxLo = (int)fmaxf(floorf(fminf(tu[0], fminf(tu[1], tu[2])) - 0.5f), 0.0f);
    const int pyLo = (int)fmaxf(floorf(fminf(tv[0], fminf(tv[1], tv[2])) - 0.5f), 0.0f);
    const int pxHi = (int)fminf(floorf(fmaxf(tu[0], fmaxf(tu[1], tu[2])) + 0.5f), (float)(cam.width - 1));
    const int pyHi = (int)fminf(floorf(fmaxf(tv[0], fmaxf(tv[1], tv[2])) + 0.5f), (float)(cam.height - 1));

    for (int py = pyLo; py <= pyHi; py++) {
      for (int px = pxLo; px <= pxHi; px++) {
        float depthHere;
        float weight[3];
        if (!triangleAtPixel(px + 0.5f, py + 0.5f, tu, tv, td, depthHere, weight)) continue;
        const int c = groundNearestCorner(t, weight);
        const unsigned int cell = (iz + (c >> 1)) * grid.nx + ix + (c & 1);
        const Packed glued = packDepthIndex(depthHere, firstCellIndex + cell);
        const int idx = py * cam.width + px;
        if (glued < notes[idx]) atomicMin(&notes[idx], glued);
      }
    }
  }
}

#endif
