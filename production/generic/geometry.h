#ifndef POINTWALK_GENERIC_GEOMETRY_H
#define POINTWALK_GENERIC_GEOMETRY_H

#include <cmath>          // sinf, cosf, atan2f, sqrtf, floorf
#include <cstring>        // memcpy
#include "color.h"        // Color
#include "cpu_and_gpu.h"  // HD
#include "point.h"        // Point

// Math shared by CPU and GPU (all HD). Axes: +x right, +y down, +z forward; metres, radians.
// Tilt: 0 level, + down. Turn: 0 ahead, + right. Grids row by row: (row, col) at row * W + col.

// ===== Camera pose =====

// A move from one frame to another: a dot becomes R * dot + t.
// Names say the frames: mount (sensor -> vehicle), vehicleToWorld.
struct Transform {
  float R[3][3];   // rotation
  float t[3];      // translation (metres)
};

// Move a dot from one frame to the next: R * dot + t.
HD inline void applyTransform(float x, float y, float z, const Transform& transform,
                              float& xOut, float& yOut, float& zOut)
{
  xOut = transform.R[0][0] * x + transform.R[0][1] * y + transform.R[0][2] * z + transform.t[0];
  yOut = transform.R[1][0] * x + transform.R[1][1] * y + transform.R[1][2] * z + transform.t[1];
  zOut = transform.R[2][0] * x + transform.R[2][1] * y + transform.R[2][2] * z + transform.t[2];
}

// worldToCamera for a camera at (Cx, Cy, Cz) in the world, turned by yaw
// (radians, + right) and pitch (radians, + up).
HD inline void setPose(Transform& worldToCamera, float Cx, float Cy, float Cz, float yaw, float pitch)
{
    float sinYaw = sinf(yaw);
    float cosYaw = cosf(yaw);
    float sinPitch = sinf(pitch);
    float cosPitch = cosf(pitch);
    worldToCamera.R[0][0] = cosYaw;
    worldToCamera.R[0][1] = 0.0f;
    worldToCamera.R[0][2] = -sinYaw;
    worldToCamera.R[1][0] = sinYaw * sinPitch;
    worldToCamera.R[1][1] = cosPitch;
    worldToCamera.R[1][2] = cosYaw * sinPitch;
    worldToCamera.R[2][0] = sinYaw * cosPitch;
    worldToCamera.R[2][1] = -sinPitch;
    worldToCamera.R[2][2] = cosYaw * cosPitch;
    worldToCamera.t[0] = -(worldToCamera.R[0][0]*Cx + worldToCamera.R[0][1]*Cy + worldToCamera.R[0][2]*Cz);
    worldToCamera.t[1] = -(worldToCamera.R[1][0]*Cx + worldToCamera.R[1][1]*Cy + worldToCamera.R[1][2]*Cz);
    worldToCamera.t[2] = -(worldToCamera.R[2][0]*Cx + worldToCamera.R[2][1]*Cy + worldToCamera.R[2][2]*Cz);
}

// The viewer skips dots nearer than this (metres) to its camera, so nearby dots don't cover the view.
const float viewerNearDepth = 1.0f;

// ===== Depth and dot number in one 64-bit note =====

// Distance bits on the left, dot number on the right: the smaller Packed is the nearer dot.
// Holds only for positive distances, whose raw float bits sort like ints. atomicMin takes this type.

typedef unsigned long long Packed;

// Distance bits on the left, dot number on the right.
HD inline Packed packDepthIndex(float depth, unsigned int index) {
    unsigned int bits;
    memcpy(&bits, &depth, 4);               // raw bits, not a conversion
    return ((Packed)bits << 32) | index;
}

// The distance back out of a Packed.
HD inline float unpackDepth(Packed packed) {
    unsigned int bits = (unsigned int)(packed >> 32);
    float depth;
    memcpy(&depth, &bits, 4);
    return depth;
}

// The dot number back out of a Packed.
HD inline unsigned int unpackIndex(Packed packed) {
    return (unsigned int)packed;
}

// ===== Moving the camera =====

// Where the camera stands and faces, for setPose.
struct Pose {
  float x, y, z;      // world, metres
  float yaw, pitch;   // radians, as in setPose
};

// One step: turn first, then walk along the ground (pitch ignored). forward, right, up in
// metres (negative: back, left, down); turn (right) and look (up) in radians.
HD inline void applyMove(Pose& pose, float forward, float right, float up, float turn, float look)
{
  pose.yaw += turn;
  pose.pitch += look;
  pose.x += forward * sinf(pose.yaw) + right * cosf(pose.yaw);
  pose.z += -1 * right * sinf(pose.yaw) + forward * cosf(pose.yaw);
  pose.y -= up;
}

// ===== 360 depth picture =====

// W columns: 0 directly behind, W/2 ahead, turning right. H rows: 0 straight up, H/2 level.

// Dots nearer than this (metres) are left out: at 0 a dot has no direction.
const float panoMinDistance = 0.1f;

// Sensor-frame dot (metres) -> u, v: column and row as decimals; distance in metres.
HD inline void sensorToPano(float x, float y, float z, int W, int H,
                           float& u, float& v, float& distance)
{
  const float pi = 3.14159265f;

  u = (atan2f(x, z) + pi) * W / (2 * pi);
  distance = sqrtf(x * x + y * y + z * z);
  float horizontalDistance = sqrtf(x * x + z * z);
  float tilt = atan2f(y, horizontalDistance);   // -pi/2 straight up, 0 level, +pi/2 straight down
  v = (tilt + pi / 2) * H / pi;
}

// ===== Range image -> vehicle frame =====

// Tilts and turns come per row and column: a real laser's rows are not evenly spaced.

// A box whose range is at or below this has no return.
const float rangeMinReturn = 0.0f;

// Unproject: tilt, turn (radians) and distance (metres) -> the dot in the sensor frame.
HD inline void sphericalToSensor(float tilt, float turn, float distance,
                                 float& xs, float& ys, float& zs)
{
  xs = distance * sinf(turn) * cosf(tilt);
  ys = distance * sinf(tilt);
  zs = distance * cosf(turn) * cosf(tilt);
}

// ===== Vehicle frame -> world frame =====

// One transform for aToB followed by bToC.
HD inline void composeTransforms(const Transform& aToB, const Transform& bToC, Transform& aToC)
{
  // bToC.R * (aToB.R * p + aToB.t) + bToC.t
  //   = (bToC.R * aToB.R) * p + (bToC.R * aToB.t + bToC.t)
  Transform out;   // a local, so aToC may be an input
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++)
      out.R[i][j] = bToC.R[i][0] * aToB.R[0][j] + bToC.R[i][1] * aToB.R[1][j] + bToC.R[i][2] * aToB.R[2][j];
    out.t[i] = bToC.R[i][0] * aToB.t[0] + bToC.R[i][1] * aToB.t[1] + bToC.R[i][2] * aToB.t[2] + bToC.t[i];
  }
  aToC = out;
}

// bToA from aToB. R must be a rotation.
HD inline void invertTransform(const Transform& aToB, Transform& bToA)
{
  // q = R * p + t  ->  p = R^T * (q - t) = R^T * q - R^T * t   (R^-1 = R^T for a rotation)
  Transform out;   // a local, so bToA may be aToB
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) out.R[i][j] = aToB.R[j][i];
    out.t[i] = -(aToB.R[0][i] * aToB.t[0] + aToB.R[1][i] * aToB.t[1] + aToB.R[2][i] * aToB.t[2]);
  }
  bToA = out;
}

// ===== Moving objects =====

// "Box" alone is a range-image box; a labelled object's 3D box is an ObjectBox.

// One object's box at one frame. Box frame: origin at the centre, x right, y down,
// z the object's forward. Centre in the vehicle frame: invertTransform(vehicleToBox).t.
struct ObjectBox {
  int object;              // 0 .. numObjects - 1, the same in every frame
  Transform vehicleToBox;  // vehicle frame -> box frame
  float halfSize[3];       // half width (x), half height (y), half length (z), metres
  int type;                // objectVehicle, objectPedestrian, objectSign, objectCyclist; 0 unknown
};

// ObjectBox.type values. Pedestrians and cyclists change shape from frame to frame.
const int objectVehicle = 1, objectPedestrian = 2, objectSign = 3, objectCyclist = 4;
const int objectEgo = 5;   // the recording vehicle itself: a path, no dots

// Added to each half size (metres): covers small label errors and the object's edge.
const float objectBoxMargin = 0.2f;

// True if the dot (vehicle frame, metres) is within halfSize + margin of the centre
// on every box axis; a dot on that surface is inside.
HD inline bool insideObjectBox(float x, float y, float z, const ObjectBox& box, float margin)
{
  float xb; float yb; float zb;
  applyTransform(x, y, z, box.vehicleToBox, xb, yb, zb);
  if (fabsf(xb) > box.halfSize[0] + margin) return false;
  if (fabsf(yb) > box.halfSize[1] + margin) return false;
  if (fabsf(zb) > box.halfSize[2] + margin) return false;
  return true;
}

// Index in boxes of the box that owns the dot (vehicle frame), or -1; sets the dot in that box's frame.
// A box holding it with margin 0 beats one holding it only with margin; then the nearest centre wins.
HD inline int objectBoxOfDot(float x, float y, float z, const ObjectBox* boxes, int numBoxes,
                             float margin, float& xb, float& yb, float& zb)
{
  int best = -1;
  bool bestReal = false;       // the best box holds the dot with margin 0
  float bestDistance2 = 0.0f;  // squared distance from the best box's centre, metres^2
  float bestX = 0.0f, bestY = 0.0f, bestZ = 0.0f;
  for (int i = 0; i < numBoxes; ++i) {
    const ObjectBox& box = boxes[i];
    float xi; float yi; float zi;
    applyTransform(x, y, z, box.vehicleToBox, xi, yi, zi);
    const float ax = fabsf(xi), ay = fabsf(yi), az = fabsf(zi);
    if (ax > box.halfSize[0] + margin) continue;
    if (ay > box.halfSize[1] + margin) continue;
    if (az > box.halfSize[2] + margin) continue;
    const bool real = ax <= box.halfSize[0] && ay <= box.halfSize[1] && az <= box.halfSize[2];
    const float distance2 = xi * xi + yi * yi + zi * zi;
    const bool wins = best < 0 || (real && !bestReal) ||
                      (real == bestReal && distance2 < bestDistance2);
    if (!wins) continue;
    best = i;
    bestReal = real;
    bestDistance2 = distance2;
    bestX = xi; bestY = yi; bestZ = zi;
  }
  xb = bestX; yb = bestY; zb = bestZ;
  return best;
}

// Box frame -> world frame for one object at one frame: one entry of the object's path.
// vehicleToWorld is the vehicle's pose at the frame the box belongs to.
HD inline void boxToWorld(const ObjectBox& box, const Transform& vehicleToWorld, Transform& out)
{
  Transform boxToVehicle;
  invertTransform(box.vehicleToBox, boxToVehicle);
  composeTransforms(boxToVehicle, vehicleToWorld, out);
}

// ===== Objects on the picture =====

// One object for one picture. boxToCamera is box -> world joined with world -> camera.
struct ObjectOnPicture {
  Transform boxToCamera;
  int present;    // 0: draw none of its dots
  int onlyStep;   // draw only the dots of this step; -1: draw every step's dots
};

// ===== Camera photos =====

// Pinhole camera, no lens distortion; camera frame x right, y down, z forward.
// Pixel (col, row) covers u in [col, col + 1), v in [row, row + 1), from the top-left.
struct CameraModel {
  int width, height;          // photo size, pixels
  float fx, fy;               // focal lengths, pixels
  float cx, cy;               // where the looking direction lands: pixels from the left and top edges
  Transform toCamera;         // vehicle -> camera for a photo, world -> camera for the viewer
};

// Dots nearer than this along z (metres), or behind, are not in the photo.
const float cameraMinDepth = 0.1f;

// Camera-frame dot (metres) -> u, v: column and row as decimals. False, u and v unset,
// if z <= cameraMinDepth. Whether (u, v) is inside the photo is the caller's test.
HD inline bool cameraToPixel(float x, float y, float z, const CameraModel& camera,
                             float& u, float& v)
{
  if (!(z > cameraMinDepth)) return false;
  u = camera.fx * x / z + camera.cx;
  v = camera.fy * y / z + camera.cy;
  return true;
}

// ===== Sky =====

// Sine of the angle above the horizon that pixel (u, v) looks along: 0 at the horizon, 1 straight up,
// negative below. camera.toCamera is world -> camera; world y is down.
HD inline float pixelUp(float u, float v, const CameraModel& camera)
{
  const float x = (u - camera.cx) / camera.fx;   // the pixel's direction in the camera frame, z = 1
  const float y = (v - camera.cy) / camera.fy;
  // The direction's world y: row 1 of the rotation's transpose times (x, y, 1).
  const float worldY = camera.toCamera.R[0][1] * x + camera.toCamera.R[1][1] * y + camera.toCamera.R[2][1];
  return -worldY / sqrtf(x * x + y * y + 1.0f);
}

const Color skyHorizon = {205, 222, 240};   // pale, at and below the horizon
const Color skyZenith = {70, 125, 205};     // deeper blue, straight up

// The sky's colour for pixelUp's value: skyHorizon at 0 and below, skyZenith at 1, a straight mix between.
HD inline Color skyColor(float up)
{
  const float t = up < 0.0f ? 0.0f : (up > 1.0f ? 1.0f : up);
  Color c;
  c.r = (unsigned char)(skyHorizon.r + (skyZenith.r - skyHorizon.r) * t + 0.5f);
  c.g = (unsigned char)(skyHorizon.g + (skyZenith.g - skyHorizon.g) * t + 0.5f);
  c.b = (unsigned char)(skyHorizon.b + (skyZenith.b - skyHorizon.b) * t + 0.5f);
  return c;
}

// ===== Height grid =====

// Square cells laid over world x-z: nx along x from x0, nz along z from z0. Metres.
struct HeightGrid {
  float x0, z0;     // the corner with the smallest x and z
  float cellSize;
  int nx, nz;
  float floorY;     // a y under every dot (y is down: larger than every dot's y)
};

// Index (iz * nx + ix) of the cell under a world dot, or -1 if it is outside the grid.
// y is ignored. A dot on a border belongs to the higher cell; the far edges are outside.
HD inline int cellOf(const HeightGrid& grid, const Point& p)
{
  float ix = floorf((p.x - grid.x0) / grid.cellSize);
  float iz = floorf((p.z - grid.z0) / grid.cellSize);
  if (!(ix >= 0.0f && ix < grid.nx && iz >= 0.0f && iz < grid.nz)) return -1;
  return static_cast<int>(iz) * grid.nx + static_cast<int>(ix);
}

// ===== Ground heights =====

// A ground height is metres above grid.floorY, up positive, one per cell, row by row.
const float heightGridNone = -1.0f;   // this cell has no ground

HD inline bool hasGround(float height) { return height >= 0.0f; }

// The height of cell (ix, iz), heightGridNone outside the grid.
HD inline float heightAt(const float* heights, const HeightGrid& grid, int ix, int iz)
{
  if (ix < 0 || ix >= grid.nx || iz < 0 || iz >= grid.nz) return heightGridNone;
  return heights[iz * grid.nx + ix];
}

// The world position of the ground at the centre of cell (ix, iz).
HD inline void groundPoint(const HeightGrid& grid, int ix, int iz, float height,
                           float& x, float& y, float& z)
{
  x = grid.x0 + (ix + 0.5f) * grid.cellSize;
  y = grid.floorY - height;
  z = grid.z0 + (iz + 0.5f) * grid.cellSize;
}

// The ground's world y at world (x, z), between the four nearest cell centres (the mesh's own
// surface to within a quad's twist). False if one of the four has no ground.
HD inline bool groundYAt(const float* heights, const HeightGrid& grid, float x, float z, float& y)
{
  const float fx = (x - grid.x0) / grid.cellSize - 0.5f;   // in cells, measured from cell 0's centre
  const float fz = (z - grid.z0) / grid.cellSize - 0.5f;
  const float ix = floorf(fx), iz = floorf(fz);
  if (!(ix >= 0.0f && ix < grid.nx - 1 && iz >= 0.0f && iz < grid.nz - 1)) return false;
  const int cx = static_cast<int>(ix), cz = static_cast<int>(iz);
  const float h00 = heightAt(heights, grid, cx, cz), h10 = heightAt(heights, grid, cx + 1, cz);
  const float h01 = heightAt(heights, grid, cx, cz + 1), h11 = heightAt(heights, grid, cx + 1, cz + 1);
  if (!(hasGround(h00) && hasGround(h10) && hasGround(h01) && hasGround(h11))) return false;
  const float ax = fx - ix, az = fz - iz;                  // 0 to 1 across the quad
  const float height = (h00 * (1.0f - ax) + h10 * ax) * (1.0f - az) + (h01 * (1.0f - ax) + h11 * ax) * az;
  y = grid.floorY - height;
  return true;
}

// ===== Ground mesh on the picture =====

// The quad between the centres of cells (ix, iz), (ix+1, iz), (ix, iz+1), (ix+1, iz+1), in that order:
// picture position u, v (pixels) and camera depth (metres) of each. False if one has no ground or is nearer than viewerNearDepth.
HD inline bool groundQuadOnPicture(const float* heights, const HeightGrid& grid, int ix, int iz,
                                   const CameraModel& cam, float u[4], float v[4], float depth[4])
{
  for (int c = 0; c < 4; c++) {
    const int cx = ix + (c & 1), cz = iz + (c >> 1);
    const float height = heightAt(heights, grid, cx, cz);
    if (!hasGround(height)) return false;
    float x, y, z, xc, yc;
    groundPoint(grid, cx, cz, height, x, y, z);
    applyTransform(x, y, z, cam.toCamera, xc, yc, depth[c]);
    if (depth[c] < viewerNearDepth) return false;
    if (!cameraToPixel(xc, yc, depth[c], cam, u[c], v[c])) return false;
  }
  return true;
}

// Twice the signed area of the triangle a, b, p on the picture.
HD inline float edgeSide(float ax, float ay, float bx, float by, float px, float py)
{
  return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

const float triangleEdgeSlack = 1e-4f;   // weights down to -slack count as inside, so shared edges leave no gap

// Is picture point (px, py) inside the triangle? If so: its camera depth there (metres) and its
// weights on the three corners in 3D (they sum to 1). False for a triangle with no area.
HD inline bool triangleAtPixel(float px, float py, const float u[3], const float v[3],
                               const float depth[3], float& depthHere, float weight[3])
{
  const float area = edgeSide(u[0], v[0], u[1], v[1], u[2], v[2]);
  if (area == 0.0f) return false;
  const float w0 = edgeSide(u[1], v[1], u[2], v[2], px, py) / area;
  const float w1 = edgeSide(u[2], v[2], u[0], v[0], px, py) / area;
  const float w2 = edgeSide(u[0], v[0], u[1], v[1], px, py) / area;
  if (!(w0 >= -triangleEdgeSlack && w1 >= -triangleEdgeSlack && w2 >= -triangleEdgeSlack)) return false;
  depthHere = 1.0f / (w0 / depth[0] + w1 / depth[1] + w2 / depth[2]);   // 1/depth is what is linear on a picture
  weight[0] = w0 / depth[0] * depthHere;
  weight[1] = w1 / depth[1] * depthHere;
  weight[2] = w2 / depth[2] * depthHere;
  return true;
}

// A quad's two triangles are corners (0, 1, 2) and (1, 3, 2): corner k of triangle t.
HD inline int groundTriangleCorner(int t, int k)
{
  if (t == 0) return k;
  return k == 0 ? 1 : (k == 1 ? 3 : 2);
}

// Which of the quad's corners (0 to 3) is nearest to a point of triangle t with these weights.
HD inline int groundNearestCorner(int t, const float weight[3])
{
  const float alongX = t == 0 ? weight[1] : weight[0] + weight[1];   // 0 at corners 0 and 2, 1 at corners 1 and 3
  const float alongZ = t == 0 ? weight[2] : weight[1] + weight[2];   // 0 at corners 0 and 1, 1 at corners 2 and 3
  return (alongX >= 0.5f ? 1 : 0) + (alongZ >= 0.5f ? 2 : 0);
}

// ===== Collisions =====

// A box seen from above, turned about the vertical only, with its height range. World x-z, metres; y is down.
struct GroundBox {
  float x, z;                    // centre
  float dirX, dirZ;              // the length axis, length 1
  float halfWidth, halfLength;
  float yTop, yBottom;           // yTop <= yBottom
};

// Half the length of b's shadow on the direction (ux, uz) (length 1).
HD inline float groundBoxShadowRadius(const GroundBox& b, float ux, float uz)
{
  const float alongLength = fabsf(b.dirX * ux + b.dirZ * uz);
  const float alongWidth = fabsf(b.dirZ * ux - b.dirX * uz);   // width axis: (dirZ, -dirX)
  return b.halfLength * alongLength + b.halfWidth * alongWidth;
}

// True if the boxes overlap; touching edges count. From above: no gap on any of the 4 edge directions
// (separating axes); and the height ranges overlap.
HD inline bool boxesTouch(const GroundBox& a, const GroundBox& b)
{
  if (a.yBottom < b.yTop || b.yBottom < a.yTop) return false;
  const float axes[4][2] = {{a.dirX, a.dirZ}, {a.dirZ, -a.dirX}, {b.dirX, b.dirZ}, {b.dirZ, -b.dirX}};
  for (int k = 0; k < 4; k++) {
    const float ux = axes[k][0], uz = axes[k][1];
    const float gap = fabsf((b.x - a.x) * ux + (b.z - a.z) * uz);   // between the two shadows' centres
    if (gap > groundBoxShadowRadius(a, ux, uz) + groundBoxShadowRadius(b, ux, uz)) return false;
  }
  return true;
}

#endif
