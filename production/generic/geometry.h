#ifndef POINTWALK_GENERIC_GEOMETRY_H
#define POINTWALK_GENERIC_GEOMETRY_H

#include <cmath>          // sinf, cosf, atan2f, sqrtf
#include "cpu_and_gpu.h"  // HD

// Math shared by the CPU and the GPU: every function is HD.
// Axes in every frame: +x right, +y down, +z forward. Distances in metres.
// Angles in radians. Tilt: 0 level, positive down. Turn: 0 straight ahead,
// positive right. Grids are stored row by row: box (row, col) is at row * W + col.

// ===== Step 4: 360 depth picture =====
// A picture W boxes wide (column 0 directly behind, turning right, W/2 straight
// ahead) and H boxes tall (row 0 straight up, H/2 level, row H straight down).

// A dot nearer than this (metres) is left out of the picture: at 0 it has no
// direction and would hide the real nearest dot. CPU and GPU both use this name.
const float panoMinDistance = 0.1f;

// A dot seen from the sensor -> where it lands in the 360 picture.
// In:  the dot in the sensor frame (metres), the picture's W and H in boxes.
// Out: u, v: column and row as decimals (217.87 is box 217); distance (metres).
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

// ===== Step 7: unprojection, range image -> vehicle frame =====
// Tilts and turns come as lists, one per row and column, because a real
// laser's rows are not evenly spaced.

// A box whose range is at or below this has no return.
const float rangeMinReturn = 0.0f;

// A move from one frame to another: a dot becomes R * dot + t.
// Variables say which frames: mount (sensor -> vehicle), vehicleToWorld.
struct Transform {
  float R[3][3];   // rotation
  float t[3];      // translation (metres)
};

// Direction and distance -> the dot as seen from the sensor (unprojection).
// In:  tilt and turn (radians), distance (metres).
// Out: the dot's x, y, z in the sensor frame (metres).
// Example: 30 deg down, 90 deg right, distance 2 -> (1.732, 1, 0).
HD inline void sphericalToSensor(float tilt, float turn, float distance,
                                 float& xs, float& ys, float& zs)
{
  xs = distance * sinf(turn) * cosf(tilt);
  ys = distance * sinf(tilt);
  zs = distance * cosf(turn) * cosf(tilt);
}

// A dot in one frame -> the same dot in the next frame.
// In:  the dot (metres), the transform from its frame to the next.
// Out: the dot in the next frame (metres).
HD inline void applyTransform(float x, float y, float z, const Transform& transform,
                              float& xOut, float& yOut, float& zOut)
{
  xOut = transform.R[0][0] * x + transform.R[0][1] * y + transform.R[0][2] * z + transform.t[0];
  yOut = transform.R[1][0] * x + transform.R[1][1] * y + transform.R[1][2] * z + transform.t[1];
  zOut = transform.R[2][0] * x + transform.R[2][1] * y + transform.R[2][2] * z + transform.t[2];
}

// ===== Step 8: merge frames, vehicle frame -> world frame =====

// Two transforms in a row -> one: first aToB, then bToC.
// In:  aToB, bToC.
// Out: aToC, so that applyTransform with aToC gives the same dot as aToB then bToC.
// Example: aToB = R {{0,0,1},{0,1,0},{-1,0,0}} (90 deg right), t (10, 0, 5);
//          bToC = same R, t (0, -1.5, 0)
//          -> aToC = R {{-1,0,0},{0,1,0},{0,0,-1}}, t (5, -1.5, -10).
HD inline void composeTransforms(const Transform& aToB, const Transform& bToC, Transform& aToC)
{
  // bToC.R * (aToB.R * p + aToB.t) + bToC.t
  //   = (bToC.R * aToB.R) * p + (bToC.R * aToB.t + bToC.t)
  Transform out;   // a local, so aToC may be the same object as an input
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++)
      out.R[i][j] = bToC.R[i][0] * aToB.R[0][j] + bToC.R[i][1] * aToB.R[1][j] + bToC.R[i][2] * aToB.R[2][j];
    out.t[i] = bToC.R[i][0] * aToB.t[0] + bToC.R[i][1] * aToB.t[1] + bToC.R[i][2] * aToB.t[2] + bToC.t[i];
  }
  aToC = out;
}

// A transform backwards: aToB -> bToA. R must be a rotation (no stretch).
// In:  aToB.
// Out: bToA, so that applying aToB then bToA gives back the dot.
// Example: R {{0,0,1},{0,1,0},{-1,0,0}}, t (10, 0, 5)
//          -> R {{0,0,-1},{0,1,0},{1,0,0}}, t (5, 0, -10).
HD inline void invertTransform(const Transform& aToB, Transform& bToA)
{
  // q = R * p + t  ->  p = R^T * (q - t) = R^T * q - R^T * t   (R^-1 = R^T for a rotation)
  Transform out;   // a local, so bToA may be the same object as aToB
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) out.R[i][j] = aToB.R[j][i];
    out.t[i] = -(aToB.R[0][i] * aToB.t[0] + aToB.R[1][i] * aToB.t[1] + aToB.R[2][i] * aToB.t[2]);
  }
  bToA = out;
}

// ===== Step 9: static scene, drop dots inside moving objects' boxes =====
// "Box" alone means a range-image box (one row, one column). The 3D box
// around a labelled object is an ObjectBox.

// One object's box at one frame. Box frame: origin at the box centre,
// x right of the object, y down, z the object's forward (along its length).
// The centre in the vehicle frame is invertTransform(vehicleToBox).t.
struct ObjectBox {
  int object;              // which object: 0 .. numObjects - 1, the same number in every frame
  Transform vehicleToBox;  // vehicle frame -> box frame
  float halfSize[3];       // half width (x), half height (y), half length (z), metres
};

// Each half size grows by this much (metres) before the drop: covers small
// label errors and the edge of the object.
const float objectBoxMargin = 0.2f;

// Is a dot inside an object box grown by a margin?
// In:  the dot (vehicle frame, metres), the box, margin (metres, added to each half size).
// Out: true if the dot, in the box frame, is within halfSize + margin of the
//      centre on all three axes. A dot exactly on the grown surface is inside.
HD inline bool insideObjectBox(float x, float y, float z, const ObjectBox& box, float margin)
{
  float xb; float yb; float zb;
  applyTransform(x, y, z, box.vehicleToBox, xb, yb, zb); // transform the dot to the box frame
  if (fabsf(xb) > box.halfSize[0] + margin) return false;
  if (fabsf(yb) > box.halfSize[1] + margin) return false;
  if (fabsf(zb) > box.halfSize[2] + margin) return false;
  return true;
}

// ===== Step 10: colour each dot from the camera photos =====

// A pinhole camera (no lens distortion). Camera frame as every frame here:
// x right, y down, z forward = the looking direction.
// Pixel (col, row) covers u in [col, col + 1) and v in [row, row + 1);
// u grows right from the photo's left edge, v grows down from its top edge.
struct CameraModel {
  int width, height;          // photo size, pixels
  float fx, fy;               // focal lengths, pixels
  float cx, cy;               // where the looking direction lands: pixels from the left and top edges
  Transform vehicleToCamera;  // vehicle frame -> camera frame
};

// A dot nearer than this along the looking direction (metres), or behind the
// camera, is not in the photo.
const float cameraMinDepth = 0.1f;

// A dot in the camera frame -> where it lands in the photo.
// In:  the dot (camera frame, metres), the camera (fx, fy, cx, cy).
// Out: u, v: column and row as decimals (pixel (col, row) = (floor u, floor v));
//      true if the dot is in front of the camera (z > cameraMinDepth); u, v
//      unset otherwise. Whether (u, v) is inside the photo is the caller's test.
HD inline bool cameraToPixel(float x, float y, float z, const CameraModel& camera,
                             float& u, float& v)
{
  if (!(z > cameraMinDepth)) return false;
  u = camera.fx * x / z + camera.cx;
  v = camera.fy * y / z + camera.cy;
  return true;
}

// ===== Step 11: lens distortion (for the pixel check and the photo export) =====

// A camera's lens distortion, OpenCV's radial-tangential model:
// radial k1, k2, k3; tangential p1, p2.
struct LensDistortion {
  float k1, k2, p1, p2, k3;
};

// A pinhole pixel (what cameraToPixel gives) -> where the real lens puts it.
// In:  u, v: pinhole pixel; the camera (fx, fy, cx, cy) and its lens.
// Out: ud, vd: the distorted pixel. With x = (u - cx) / fx, y = (v - cy) / fy,
//      r2 = x^2 + y^2, radial = 1 + k1 r2 + k2 r2^2 + k3 r2^3:
//        xd = x radial + 2 p1 x y + p2 (r2 + 2 x^2)
//        yd = y radial + p1 (r2 + 2 y^2) + 2 p2 x y
//      ud = fx xd + cx, vd = fy yd + cy.
HD inline void distortPixel(float u, float v, const CameraModel& camera, const LensDistortion& lens,
                            float& ud, float& vd)
{
  const float x = (u - camera.cx) / camera.fx;
  const float y = (v - camera.cy) / camera.fy;
  const float r2 = x * x + y * y;
  const float radial = 1.0f + r2 * (lens.k1 + r2 * (lens.k2 + r2 * lens.k3));
  const float xd = x * radial + 2.0f * lens.p1 * x * y + lens.p2 * (r2 + 2.0f * x * x);
  const float yd = y * radial + lens.p1 * (r2 + 2.0f * y * y) + 2.0f * lens.p2 * x * y;
  ud = camera.fx * xd + camera.cx;
  vd = camera.fy * yd + camera.cy;
}

#endif
