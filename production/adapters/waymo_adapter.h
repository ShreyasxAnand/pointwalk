#ifndef POINTWALK_ADAPTERS_WAYMO_ADAPTER_H
#define POINTWALK_ADAPTERS_WAYMO_ADAPTER_H

// Waymo calibration, poses, boxes and cameras -> Pointwalk types. The only code that knows Waymo's axes.
// Waymo (x fwd, y left, z up) -> ours (x right, y down, z fwd): x = -yW, y = -zW, z = xW.

#include <cmath>       // atan2, cos, sin
#include <cstdio>      // fprintf
#include <vector>
#include "../waymo/waymofile.h"       // WaymoLaserCalibration, WaymoPose, WaymoBox, WaymoCameraCalibration
#include "../generic/geometry.h"     // Transform, ObjectBox, CameraModel, invertTransform

// Top lidar: one tilt per row (radians, positive down); false if the beam table size is not H.
// Waymo lists beams lowest first, up positive; row 0 is the top: reverse, negate.
inline bool waymoTopLidarTilt(const WaymoLaserCalibration& cal, int H,
                           std::vector<float>& tiltOfRow)
{
  if (static_cast<int>(cal.beamValues.size()) != H) {
    fprintf(stderr, "laser %d: beam table has %d entries, the range image has %d rows\n",
            cal.laser, static_cast<int>(cal.beamValues.size()), H);
    return false;
  }
  tiltOfRow.resize(H);
  for (int row = 0; row < H; row++) {
    tiltOfRow[row] = -static_cast<float>(cal.beamValues[H - 1 - row]);
  }
  return true;
}

// Side lidars (lasers 2-5, no beam table): one tilt per row (radians, positive down), rows evenly
// spread from beamMin to beamMax (Waymo: up positive), each at the centre of its slice; row 0 is the top.
inline void waymoSideLidarTilt(const WaymoLaserCalibration& cal, int H,
                               std::vector<float>& tiltOfRow)
{
  tiltOfRow.resize(H);
  const double slice = (cal.beamMax - cal.beamMin) / H;
  for (int row = 0; row < H; row++) {
    const double up = cal.beamMax - (row + 0.5) * slice;   // waymo angle, up = positive
    tiltOfRow[row] = -static_cast<float>(up);  // switch to our convention, positive = down
  }
}

// One turn per column centre (radians, positive right), from the sensor's forward.
// Includes the mount's yaw (az_correction); mount.R removes it again.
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

// Waymo 4x4 (row-major, Waymo axes both sides) -> Transform (our axes both sides).
// x = -yW, y = -zW, z = xW; an R entry flips sign when exactly one of its indices is x or y.
inline void waymoMatrixToTransform(const double* M, Transform& out)
{
  out.t[0] = static_cast<float>(-M[7]);    // right   = -left
  out.t[1] = static_cast<float>(-M[11]);   // down    = -up
  out.t[2] = static_cast<float>( M[3]);    // forward = forward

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

// The mount: Waymo's sensor -> vehicle extrinsic, in our axes.
inline void waymoSensorToVehicle(const WaymoLaserCalibration& cal, Transform& mount)
{
  waymoMatrixToTransform(cal.extrinsic, mount);
}

// ===== Vehicle frame -> world frame =====

// A frame's vehicle -> world, minus origin (Waymo world axes, metres), in our axes.
// Subtract in doubles first: world shifts are thousands of metres, too big for floats.
inline void waymoVehicleToWorld(const WaymoPose& pose, const double origin[3],
                                Transform& vehicleToWorld)
{
  double M[12];
  for (int i = 0; i < 12; i++) M[i] = pose.vehicleToWorld[i];
  M[3]  -= origin[0];
  M[7]  -= origin[1];
  M[11] -= origin[2];
  waymoMatrixToTransform(M, vehicleToWorld);
}

// One box's lidar_pose (roll, pitch, yaw rad; x, y, z m) minus origin -> vehicle -> world, our axes.
// R = Rz(yaw) Ry(pitch) Rx(roll); origin subtracted in doubles.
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

// ===== Moving objects =====

// One Waymo box (centre m, size length/width/height, heading rad about up) -> ObjectBox.
// Box -> vehicle is Rz(heading) then the centre; sizes: length -> z, width -> x, height -> y.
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
  out.type = box.type;   // Waymo's type numbers are the objectVehicle .. objectCyclist values
  out.halfSize[0] = static_cast<float>(box.size[1] / 2);   // width
  out.halfSize[1] = static_cast<float>(box.size[2] / 2);   // height
  out.halfSize[2] = static_cast<float>(box.size[0] / 2);   // length
}

// Our own vehicle as an ObjectBox, for dropping lidar self-hits: 5.2 m x 2.4 m, every height,
// centred at x_W = +1.45 m (Waymo's origin is near the rear axle; mounts span -1.15 to +4.07 m).
inline void waymoEgoBox(ObjectBox& out)
{
  const double M[12] = { 1, 0, 0, 1.45,   0, 1, 0, 0,   0, 0, 1, 0 };
  Transform boxToVehicle;
  waymoMatrixToTransform(M, boxToVehicle);
  invertTransform(boxToVehicle, out.vehicleToBox);
  out.object = -1;
  out.halfSize[0] = 1.2f;     // width
  out.halfSize[1] = 1.0e4f;   // height: all
  out.halfSize[2] = 2.6f;     // length
}

// Our own vehicle as a box for drawing, from the laser mounts (rear -1.15 m, front +4.07 m, sides
// +-1.025 m in Waymo x, y). Height 1.8 m from Waymo z = 0: a guess, unused by the top-down map.
inline void waymoEgoShape(ObjectBox& out)
{
  const double M[12] = { 1, 0, 0, 1.46,   0, 1, 0, 0,   0, 0, 1, 0.9 };
  Transform boxToVehicle;
  waymoMatrixToTransform(M, boxToVehicle);
  invertTransform(boxToVehicle, out.vehicleToBox);
  out.object = -1;
  out.type = objectEgo;
  out.halfSize[0] = 1.025f;   // width
  out.halfSize[1] = 0.9f;     // height
  out.halfSize[2] = 2.61f;    // length
}

// ===== Cameras =====

// One camera's calibration -> CameraModel. Waymo's camera frame uses vehicle axes, so the
// pinhole maps with no sign change: fx = f_u, fy = f_v, cx = c_u, cy = c_v. Distortion unused.
inline void waymoCameraModel(const WaymoCameraCalibration& cal, CameraModel& camera)
{
  Transform cameraToVehicle;
  waymoMatrixToTransform(cal.extrinsic, cameraToVehicle);
  invertTransform(cameraToVehicle, camera.toCamera);
  camera.width = cal.width;
  camera.height = cal.height;
  camera.fx = static_cast<float>(cal.f_u);
  camera.fy = static_cast<float>(cal.f_v);
  camera.cx = static_cast<float>(cal.c_u);
  camera.cy = static_cast<float>(cal.c_v);
}

// One camera's lens scaled to `width` pixels wide (pixel centres scaled; distortion dropped), and
// box -> camera for the ego box of waymoEgoShape. lens.toCamera is left as the identity.
inline void waymoEgoCamera(const WaymoCameraCalibration& cal, int width, CameraModel& lens, Transform& boxToCamera)
{
  const double s = static_cast<double>(width) / cal.width;
  lens.width = width;
  lens.height = static_cast<int>(lround(cal.height * s));
  lens.fx = static_cast<float>(cal.f_u * s);
  lens.fy = static_cast<float>(cal.f_v * s);
  lens.cx = static_cast<float>((cal.c_u + 0.5) * s - 0.5);
  lens.cy = static_cast<float>((cal.c_v + 0.5) * s - 0.5);
  lens.toCamera = Transform();
  for (int i = 0; i < 3; i++) lens.toCamera.R[i][i] = 1.0f;

  CameraModel full;
  waymoCameraModel(cal, full);   // full.toCamera: vehicle -> camera
  ObjectBox ego;
  waymoEgoShape(ego);
  Transform boxToVehicle;
  invertTransform(ego.vehicleToBox, boxToVehicle);
  composeTransforms(boxToVehicle, full.toCamera, boxToCamera);
}

// ===== Motion compensation =====

// out = A * B, Waymo 4x4 row-major doubles.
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

// One box's lidar_pose -> Waymo 4x4 vehicle -> world, as waymoVehicleToWorldPerBox but no origin.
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

// Vehicle at the box's capture time -> vehicle at the frame instant, our axes:
// inverse(frame pose) * box pose, in doubles. Identity when boxPose is all zeros (no return).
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

// Vehicle at the frame instant -> camera at photo time, our axes:
// inverse(extrinsic) * inverse(photo pose) * frame pose, in doubles.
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
