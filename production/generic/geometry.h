#ifndef POINTWALK_GENERIC_GEOMETRY_H
#define POINTWALK_GENERIC_GEOMETRY_H

#include <cmath>          // sinf, cosf, atan2f, sqrtf
#include <cstring>        // memcpy
#include "cpu_and_gpu.h"  // HD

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
};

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

#endif
