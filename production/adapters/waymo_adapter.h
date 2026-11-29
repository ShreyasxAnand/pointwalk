#ifndef POINTWALK_ADAPTERS_WAYMO_ADAPTER_H
#define POINTWALK_ADAPTERS_WAYMO_ADAPTER_H

// Waymo adapter: one laser's raw calibration -> tilts, turns and the mount for
// geometry.h; a frame's raw pose -> vehicleToWorld; a labelled box -> an
// ObjectBox; a camera's calibration -> a CameraModel. The only code that knows
// Waymo's conventions.
// Waymo axes: x forward, y left, z up. Raw file layout: waymo/DATA_FORMAT.md.

#include <cmath>       // atan2, cos, sin
#include <cstdio>      // fprintf
#include <vector>
#include "../waymo/waymofile.h"       // WaymoLaserCalibration, WaymoPose, WaymoBox, WaymoCameraCalibration
#include "../generic/geometry.h"     // Transform, ObjectBox, CameraModel, invertTransform

// The tilt of each row.
// In:  the laser's calibration, the number of rows.
// Out: one tilt per row (radians); false, with a message, if the table size is wrong.
// Waymo lists beams lowest first, up positive; row 0 is the top: reverse, negate.
inline bool waymoTiltOfRow(const WaymoLaserCalibration& cal, int H,
                           std::vector<float>& tiltOfRow)
{
  if (static_cast<int>(cal.beamValues.size()) != H) {
    fprintf(stderr, "laser %d: beam table has %d entries, the range image has %d rows "
                    "(lasers 2 to 5 have no beam table and are not supported yet)\n",
            cal.laser, static_cast<int>(cal.beamValues.size()), H);
    return false;
  }
  tiltOfRow.resize(H);
  for (int row = 0; row < H; row++) {
    tiltOfRow[row] = -static_cast<float>(cal.beamValues[H - 1 - row]);
  }
  return true;
}

// The turn of each column, measured from the sensor's own forward.
// In:  the laser's calibration, the number of columns.
// Out: one turn per column (radians, rising right; Waymo's azimuth formula, sign flipped).
// At column centres; middle = vehicle forward. Adds the mount's yaw; mount.R removes it.
inline void waymoTurnOfColumn(const WaymoLaserCalibration& cal, int W,
                              std::vector<float>& turnOfColumn)
{
  turnOfColumn.resize(W);
  const double pi = 3.14159265358979323846;
  double az_correction = atan2(cal.extrinsic[4], cal.extrinsic[0]);
  for (int col = 0; col < W; col++) {
    turnOfColumn[col] = static_cast<float>(-(pi - (col + 0.5) * 2.0 * pi / W) + az_correction);
  }
}

// Any Waymo 4x4 (Waymo axes on both sides) -> a Transform in Pointwalk axes
// on both sides. Used for the mount (step 7) and the pose (step 8).
// In:  M: 4x4, row by row, rotation top-left 3x3, translation last column.
// Out: out, Pointwalk axes on both sides.
inline void waymoMatrixToTransform(const double* M, Transform& out)
{
  // Waymo's matrix, row-major:
  //    [0]  [1]  [2]  | [3]     rows and columns: Waymo x, y, z
  //    [4]  [5]  [6]  | [7]     last column: translation
  //    [8]  [9]  [10] | [11]
  //
  // Axis mapping:  Pointwalk x (right)   = -Waymo y (left)
  //                Pointwalk y (down)    = -Waymo z (up)
  //                Pointwalk z (forward) = +Waymo x (forward)
  out.t[0] = static_cast<float>(-M[7]);    // right   = -left
  out.t[1] = static_cast<float>(-M[11]);   // down    = -up
  out.t[2] = static_cast<float>( M[3]);    // forward = forward

  // Rotation. Each Pointwalk x or y index carries a minus sign: none or both
  // -> plus, exactly one -> minus.
  out.R[0][0] = static_cast<float>( M[5]);    // x from x:  Waymo y from y
  out.R[0][1] = static_cast<float>( M[6]);    // x from y:  Waymo y from z
  out.R[0][2] = static_cast<float>(-M[4]);    // x from z:  Waymo y from x

  out.R[1][0] = static_cast<float>( M[9]);    // y from x:  Waymo z from y
  out.R[1][1] = static_cast<float>( M[10]);   // y from y:  Waymo z from z
  out.R[1][2] = static_cast<float>(-M[8]);    // y from z:  Waymo z from x

  out.R[2][0] = static_cast<float>(-M[1]);    // z from x:  Waymo x from y
  out.R[2][1] = static_cast<float>(-M[2]);    // z from y:  Waymo x from z
  out.R[2][2] = static_cast<float>( M[0]);    // z from z:  Waymo x from x
}

// The mount: Waymo's sensor -> vehicle matrix, rewritten in Pointwalk axes.
// In:  the laser's calibration (extrinsic: 4x4, row by row, Waymo axes).
// Out: the mount, Pointwalk axes on both sides.
inline void waymoSensorToVehicle(const WaymoLaserCalibration& cal, Transform& mount)
{
  waymoMatrixToTransform(cal.extrinsic, mount);
}

// ===== Step 8: merge frames, vehicle frame -> world frame =====

// One frame's pose: Waymo's vehicle -> world matrix, re-centred, in Pointwalk axes.
// In:  the pose (vehicleToWorld: 4x4, row by row, Waymo axes, doubles; shifts
//      are thousands of metres), the world origin to subtract (Waymo world
//      axes, metres, doubles).
// Out: vehicleToWorld, Pointwalk axes on both sides, shift small enough for floats.
// The subtraction must happen in doubles, before waymoMatrixToTransform casts.
inline void waymoVehicleToWorld(const WaymoPose& pose, const double origin[3],
                                Transform& vehicleToWorld)
{
  double M[12];  
  for (int i = 0; i < 12; i++) M[i] = pose.vehicleToWorld[i];
  M[3]  -= origin[0];   // shift x
  M[7]  -= origin[1];   // shift y
  M[11] -= origin[2];   // shift z
  waymoMatrixToTransform(M, vehicleToWorld);
}

// One box's pose: Waymo's per-box vehicle -> world, re-centred, in Pointwalk axes.
// In:  pose: roll, pitch, yaw (radians), x, y, z (metres, Waymo world axes),
//      vehicle -> world, one box of a WaymoLidarPose. Rotation
//      R = Rz(yaw) * Ry(pitch) * Rx(roll): roll applied first. All six zero
//      means the box has no return.
//      origin: the world origin to subtract (Waymo world axes, metres, doubles).
// Out: vehicleToWorld, Pointwalk axes on both sides.
// Subtract the origin in doubles before anything becomes a float; the axis
// change is waymoMatrixToTransform's (build a Waymo 4x4 and call it).
inline void waymoVehicleToWorldPerBox(const float pose[6], const double origin[3],
                                      Transform& vehicleToWorld)
{
  const double cr = cos(pose[0]), sr = sin(pose[0]);   // roll:  about Waymo x
  const double cp = cos(pose[1]), sp = sin(pose[1]);   // pitch: about Waymo y
  const double cy = cos(pose[2]), sy = sin(pose[2]);   // yaw:   about Waymo z

  double M[12];
  M[0] = cy * cp;   M[1] = cy * sp * sr - sy * cr;   M[2]  = cy * sp * cr + sy * sr;   M[3]  = pose[3] - origin[0];
  M[4] = sy * cp;   M[5] = sy * sp * sr + cy * cr;   M[6]  = sy * sp * cr - cy * sr;   M[7]  = pose[4] - origin[1];
  M[8] = -sp;       M[9] = cp * sr;                  M[10] = cp * cr;                  M[11] = pose[5] - origin[2];
  waymoMatrixToTransform(M, vehicleToWorld);
}

// ===== Step 9: static scene, drop dots inside moving objects' boxes =====

// One Waymo box -> an ObjectBox.
// In:  box: centre cx, cy, cz (Waymo vehicle axes, metres, middle of the box);
//      size sx (length, along heading), sy (width), sz (height);
//      heading h (radians, about Waymo +z (up), 0 = Waymo +x, positive turns left).
//      object: the object's number (0 .. numObjects - 1).
// Out: out, Pointwalk axes.
//
// Box -> vehicle in Waymo axes: Rz(h), then shift by the centre:
//    [ cos h  -sin h  0 | cx ]
//    [ sin h   cos h  0 | cy ]
//    [ 0       0      1 | cz ]
// waymoMatrixToTransform maps it to Pointwalk (x = -Waymo y, y = -Waymo z, z = Waymo x):
//    R = [ cos h  0  -sin h ]     columns = the box's axes in the vehicle frame:
//        [ 0      1   0     ]       right (cos h, 0, sin h), down (0, 1, 0),
//        [ sin h  0   cos h ]       forward (-sin h, 0, cos h)  -> Pointwalk turn = -h
//    t = (-cy, -cz, cx)
// Sizes: Waymo x (length) -> box z, y (width) -> box x, z (height) -> box y.
inline void waymoBoxToObjectBox(const WaymoBox& box, int object, ObjectBox& out)
{
  const double c = cos(box.heading), s = sin(box.heading);
  const double M[12] = { c, -s, 0, box.center[0],
                         s,  c, 0, box.center[1],
                         0,  0, 1, box.center[2] };
  Transform boxToVehicle;
  waymoMatrixToTransform(M, boxToVehicle);
  invertTransform(boxToVehicle, out.vehicleToBox);
  out.object = object;
  out.halfSize[0] = static_cast<float>(box.size[1] / 2);   // width
  out.halfSize[1] = static_cast<float>(box.size[2] / 2);   // height
  out.halfSize[2] = static_cast<float>(box.size[0] / 2);   // length
}

// ===== Step 10: colour each dot from the camera photos =====

// One camera's calibration -> a CameraModel.
// In:  cal: f_u, f_v, c_u, c_v (pixels), width, height, extrinsic (4x4 row by
//      row, camera -> vehicle, Waymo axes on both sides).
// Out: camera.
// Waymo's camera frame has Waymo's vehicle axes: x = looking direction, y left,
// z up (data: the extrinsic's columns, det 1). So waymoMatrixToTransform maps
// both sides at once:
//   Pointwalk x (right) = -Waymo y,  y (down) = -Waymo z,  z (forward) = Waymo x.
// Waymo's pinhole, no distortion (from memory; the pixel check tests it):
//   u = c_u - f_u * yW / xW,   v = c_v - f_v * zW / xW
// With yW = -x, zW = -y, xW = z (Pointwalk camera frame):
//   u = c_u + f_u * x / z,     v = c_v + f_v * y / z
// -> fx = f_u, fy = f_v, cx = c_u, cy = c_v: no sign change.
// k1 k2 p1 p2 k3: not used in version 1; waymoLensDistortion (step 11) copies them.
inline void waymoCameraModel(const WaymoCameraCalibration& cal, CameraModel& camera)
{
  Transform cameraToVehicle;
  waymoMatrixToTransform(cal.extrinsic, cameraToVehicle);
  invertTransform(cameraToVehicle, camera.vehicleToCamera);
  camera.width = cal.width;
  camera.height = cal.height;
  camera.fx = static_cast<float>(cal.f_u);
  camera.fy = static_cast<float>(cal.f_v);
  camera.cx = static_cast<float>(cal.c_u);
  camera.cy = static_cast<float>(cal.c_v);
}

// Step 11: one camera's lens distortion. Waymo's k1 k2 p1 p2 k3 act on the
// pinhole coordinates (-yW / xW, -zW / xW), which are (x / z, y / z) in the
// Pointwalk camera frame, so they are copied unchanged.
inline void waymoLensDistortion(const WaymoCameraCalibration& cal, LensDistortion& lens)
{
  lens.k1 = static_cast<float>(cal.k1);
  lens.k2 = static_cast<float>(cal.k2);
  lens.p1 = static_cast<float>(cal.p1);
  lens.p2 = static_cast<float>(cal.p2);
  lens.k3 = static_cast<float>(cal.k3);
}

// ===== Motion compensation (after step 11): per-dot poses, the photo's own pose =====

// Helpers for Waymo 4x4 rigid matrices, row by row, doubles.
inline void waymoMultiply4(const double A[16], const double B[16], double out[16])
{
  double C[16];
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
      C[4 * i + j] = A[4 * i] * B[j] + A[4 * i + 1] * B[4 + j] + A[4 * i + 2] * B[8 + j] + A[4 * i + 3] * B[12 + j];
  for (int k = 0; k < 16; k++) out[k] = C[k];
}

// Inverse of a rigid 4x4: [R^T | -R^T t].
inline void waymoRigidInverse(const double M[16], double out[16])
{
  double C[16];
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) C[4 * i + j] = M[4 * j + i];
    C[4 * i + 3] = -(M[i] * M[3] + M[4 + i] * M[7] + M[8 + i] * M[11]);
  }
  C[12] = 0; C[13] = 0; C[14] = 0; C[15] = 1;
  for (int k = 0; k < 16; k++) out[k] = C[k];
}

// One box's lidar_pose (roll, pitch, yaw, x, y, z) -> a Waymo 4x4 vehicle -> world,
// R = Rz(yaw) Ry(pitch) Rx(roll), the same as waymoVehicleToWorldPerBox, no origin.
inline void waymoBoxPoseMatrix(const float pose[6], double M[16])
{
  const double cr = cos(pose[0]), sr = sin(pose[0]);
  const double cp = cos(pose[1]), sp = sin(pose[1]);
  const double cy = cos(pose[2]), sy = sin(pose[2]);
  M[0] = cy * cp;   M[1] = cy * sp * sr - sy * cr;   M[2]  = cy * sp * cr + sy * sr;   M[3]  = pose[3];
  M[4] = sy * cp;   M[5] = sy * sp * sr + cy * cr;   M[6]  = sy * sp * cr - cy * sr;   M[7]  = pose[4];
  M[8] = -sp;       M[9] = cp * sr;                  M[10] = cp * cr;                  M[11] = pose[5];
  M[12] = 0;        M[13] = 0;                       M[14] = 0;                        M[15] = 1;
}

// Motion compensation for one range-image box.
// In:  framePose: the frame's vehicle -> world (Waymo axes, doubles);
//      boxPose: where the vehicle was when this box was measured (lidar_pose:
//      roll, pitch, yaw, x, y, z; vehicle -> world, Waymo axes). Six zeros: no return.
// Out: captureToFrame: vehicle frame at the box's capture time -> vehicle frame at
//      the frame instant, Pointwalk axes on both sides:
//      inverse(frame vehicleToWorld) * box vehicleToWorld, all in doubles (the
//      world shifts, thousands of metres, cancel before anything becomes a float).
//      Identity for a box with no return.
inline void waymoCaptureToFrameVehicle(const WaymoPose& framePose, const float boxPose[6],
                                       Transform& captureToFrame)
{
  bool empty = true;
  for (int i = 0; i < 6; i++) empty = empty && boxPose[i] == 0.0f;
  if (empty) {
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) captureToFrame.R[i][j] = i == j ? 1.0f : 0.0f;
      captureToFrame.t[i] = 0.0f;
    }
    return;
  }
  double D[16], frameInverse[16], M[16];
  waymoBoxPoseMatrix(boxPose, D);
  waymoRigidInverse(framePose.vehicleToWorld, frameInverse);
  waymoMultiply4(frameInverse, D, M);
  waymoMatrixToTransform(M, captureToFrame);
}

// The camera transform for one photo, with the photo's own pose.
// In:  framePose: the frame's vehicle -> world; photoVehicleToWorld: the photo's
//      pose.transform (vehicle -> world when the photo was taken); extrinsic:
//      camera -> vehicle (all Waymo axes, 4x4 row by row, doubles).
// Out: vehicleToCamera: vehicle frame at the frame instant -> camera frame,
//      Pointwalk axes on both sides: inverse(extrinsic) * inverse(photo pose) *
//      frame pose, in doubles. Equal to the mount alone when the two poses are equal.
inline void waymoFrameVehicleToCamera(const WaymoPose& framePose, const double photoVehicleToWorld[16],
                                      const double extrinsic[16], Transform& vehicleToCamera)
{
  double photoInverse[16], extrinsicInverse[16], A[16], M[16];
  waymoRigidInverse(photoVehicleToWorld, photoInverse);
  waymoRigidInverse(extrinsic, extrinsicInverse);
  waymoMultiply4(photoInverse, framePose.vehicleToWorld, A);
  waymoMultiply4(extrinsicInverse, A, M);
  waymoMatrixToTransform(M, vehicleToCamera);
}

#endif
