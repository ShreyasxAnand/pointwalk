// Step 11: every photo's camera, the moving-object outlines in it, and our own
// pixels for a sample of start points, for the trainer export (gsplat/export_colmap.py).
// Usage: export_cameras <converted folder> <start points file> <output text file>
//
// One photo per (frame, camera), frames in order, cameras by Waymo name. Lines:
//   P photo frame camera width height fx fy cx cy k1 k2 p1 p2 k3  R(9, row by row) t(3)
//       the camera -> world transform of this photo: the photo's own pose
//       (vehicle -> world at the photo, same world origin as merge_drive:
//       frame 0's vehicle position) composed with the camera mount.
//       Camera frame: x right, y down, z forward (the Pointwalk camera frame).
//   M photo object n  u1 v1 ... un vn
//       one moving object's box (step 9's moving objects, at the frame instant,
//       each half size grown by photoMaskMargin), in the pinhole photo (no
//       distortion): its corners in front of the camera and the points where
//       its edges cross the near plane. The mask is their convex hull.
//   S photo point u v
//       our pixel (cameraToPixel, pinhole) for start point number `point`,
//       every sampleStep-th start point that lands inside the photo, through
//       world -> vehicle (the photo's pose) -> camera (the mount).
// Host only (no kernel). Normally started by run_export.py --export. Exits with 1 on an error.

#include <cstdio>
#include <string>
#include <vector>
#include "generic/point.h"              // Point
#include "generic/color.h"              // Color
#include "generic/pointcloud.h"         // readPointCloud
#include "generic/geometry.h"           // Transform, applyTransform, composeTransforms, invertTransform,
                                        // CameraModel, cameraToPixel, LensDistortion, ObjectBox
#include "lens.h"                       // LensDistortion, loadWaymoLensDistortions (this folder)
#include "generic/moving_objects.h"     // movingObjectMinTravel
#include "adapters/waymo_frame.h"       // loadWaymoPoses, waymoPositionOf, loadWaymoCameras,
                                        // loadWaymoLensDistortions, loadWaymoMovingObjectBoxes, waymoPhotoPath
#include "adapters/waymo_adapter.h"     // waymoVehicleToWorld

// Each half size of a moving object's box grows by this much (metres) for the
// photo masks. Set by the user (2026-11-28): wider than step 9's objectBoxMargin
// (0.2 m), so the mask also covers what the 2D outline of a box misses.
const float photoMaskMargin = 0.5f;
// Box corners are clipped at this depth (metres) before projecting; above cameraMinDepth.
const float maskNearPlane = 0.2f;
// Every sampleStep-th start point goes into the export check.
const int sampleStep = 37;

int main(int argc, char** argv) {
  if (argc != 4) {
    fprintf(stderr, "usage: %s <converted folder> <start points file> <output text file>\n", argv[0]);
    return 1;
  }
  const std::string folder = argv[1];

  std::vector<WaymoPose> poses;
  if (!loadWaymoPoses(folder.c_str(), poses)) return 1;
  const int numFrames = static_cast<int>(poses.size());
  double origin[3];
  waymoPositionOf(poses[0], origin);
  std::vector<CameraModel> cameras;
  std::vector<int> cameraNames;
  std::vector<LensDistortion> lenses;
  if (!loadWaymoCameras(folder.c_str(), cameras, cameraNames)) return 1;
  if (!loadWaymoLensDistortions(folder.c_str(), cameraNames, lenses)) return 1;
  std::vector<std::vector<ObjectBox>> movingBoxesOfFrame;
  int numMoving = 0, numObjects = 0;
  if (!loadWaymoMovingObjectBoxes(folder.c_str(), poses, origin, movingObjectMinTravel,
                                  movingBoxesOfFrame, numMoving, numObjects)) return 1;
  std::vector<Point> startPoints;
  std::vector<Color> startColors;
  if (!readPointCloud(argv[2], startPoints, startColors)) return 1;

  // Cameras by Waymo name (loadWaymoCameras puts the front camera last).
  std::vector<int> byName(cameras.size());
  for (size_t k = 0; k < byName.size(); k++) byName[k] = static_cast<int>(k);
  for (size_t a = 0; a < byName.size(); a++)
    for (size_t b = a + 1; b < byName.size(); b++)
      if (cameraNames[byName[b]] < cameraNames[byName[a]]) std::swap(byName[a], byName[b]);

  FILE* out = fopen(argv[3], "w");
  if (!out) {
    fprintf(stderr, "%s: cannot open for writing\n", argv[3]);
    return 1;
  }
  int photo = 0;
  long long samples = 0, outlines = 0;
  WaymoPhoto raw;
  for (int frame = 0; frame < numFrames; frame++) {
    Transform frameVehicleToWorld;
    waymoVehicleToWorld(poses[frame], origin, frameVehicleToWorld);
    for (int k : byName) {
      const CameraModel& cam = cameras[k];
      const LensDistortion& lens = lenses[k];
      char path[1024];
      waymoPhotoPath(path, sizeof path, folder.c_str(), frame, cameraNames[k]);
      if (!readWaymoPhoto(path, raw)) return 1;
      if (raw.width != cam.width || raw.height != cam.height) {
        fprintf(stderr, "%s: %d x %d, the calibration says %d x %d\n", path, raw.width, raw.height, cam.width, cam.height);
        return 1;
      }
      WaymoPose photoPose;
      photoPose.timestamp = raw.timestamp;
      for (int i = 0; i < 16; i++) photoPose.vehicleToWorld[i] = raw.vehicleToWorld[i];
      Transform photoVehicleToWorld, worldToVehicle, cameraToVehicle, cameraToWorld, worldToCamera;
      waymoVehicleToWorld(photoPose, origin, photoVehicleToWorld);
      invertTransform(photoVehicleToWorld, worldToVehicle);
      invertTransform(cam.toCamera, cameraToVehicle);
      composeTransforms(cameraToVehicle, photoVehicleToWorld, cameraToWorld);
      invertTransform(cameraToWorld, worldToCamera);

      fprintf(out, "P %d %d %d %d %d %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g", photo, frame, cameraNames[k],
              cam.width, cam.height, cam.fx, cam.fy, cam.cx, cam.cy, lens.k1, lens.k2, lens.p1, lens.p2, lens.k3);
      for (int i = 0; i < 9; i++) fprintf(out, " %.9g", cameraToWorld.R[i / 3][i % 3]);
      for (int i = 0; i < 3; i++) fprintf(out, " %.9g", cameraToWorld.t[i]);
      fprintf(out, "\n");

      // Moving objects: box corners -> vehicle (frame pose) -> world -> camera (photo pose).
      for (const ObjectBox& box : movingBoxesOfFrame[frame]) {
        Transform boxToVehicle, boxToWorld, boxToCamera;
        invertTransform(box.vehicleToBox, boxToVehicle);
        composeTransforms(boxToVehicle, frameVehicleToWorld, boxToWorld);
        composeTransforms(boxToWorld, worldToCamera, boxToCamera);
        float corner[8][3];
        for (int c = 0; c < 8; c++) {
          const float bx = (c & 1 ? 1 : -1) * (box.halfSize[0] + photoMaskMargin);
          const float by = (c & 2 ? 1 : -1) * (box.halfSize[1] + photoMaskMargin);
          const float bz = (c & 4 ? 1 : -1) * (box.halfSize[2] + photoMaskMargin);
          applyTransform(bx, by, bz, boxToCamera, corner[c][0], corner[c][1], corner[c][2]);
        }
        std::vector<float> uv;
        auto project = [&](float x, float y, float z) {
          float u, v;
          if (cameraToPixel(x, y, z, cam, u, v)) { uv.push_back(u); uv.push_back(v); }
        };
        for (int c = 0; c < 8; c++)
          if (corner[c][2] >= maskNearPlane) project(corner[c][0], corner[c][1], corner[c][2]);
        for (int a = 0; a < 8; a++)
          for (int bit = 1; bit < 8; bit <<= 1) {
            const int b = a | bit;           // the 12 edges: corners differing in one bit
            if (b == a) continue;
            const float za = corner[a][2], zb = corner[b][2];
            if ((za < maskNearPlane) == (zb < maskNearPlane)) continue;
            const float s = (maskNearPlane - za) / (zb - za);
            project(corner[a][0] + s * (corner[b][0] - corner[a][0]),
                    corner[a][1] + s * (corner[b][1] - corner[a][1]), maskNearPlane * 1.0001f);
          }
        if (uv.size() < 6) continue;         // fewer than 3 points: nothing in front
        fprintf(out, "M %d %d %zu", photo, box.object, uv.size() / 2);
        for (float x : uv) fprintf(out, " %.3f", x);
        fprintf(out, "\n");
        outlines++;
      }

      // Export check samples: our own projection, through the photo's pose and the mount.
      for (size_t i = 0; i < startPoints.size(); i += sampleStep) {
        float xv, yv, zv, xc, yc, zc, u, v;
        applyTransform(startPoints[i].x, startPoints[i].y, startPoints[i].z, worldToVehicle, xv, yv, zv);
        applyTransform(xv, yv, zv, cam.toCamera, xc, yc, zc);
        if (!cameraToPixel(xc, yc, zc, cam, u, v)) continue;
        if (u < 0 || u >= cam.width || v < 0 || v >= cam.height) continue;
        fprintf(out, "S %d %zu %.6f %.6f\n", photo, i, u, v);
        samples++;
      }
      photo++;
    }
  }
  if (fclose(out) != 0) {
    fprintf(stderr, "%s: write failed\n", argv[3]);
    return 1;
  }
  printf("%d photos (%d frames x %zu cameras), %zu start points; %lld moving-object outlines "
         "(%d of %d objects move, margin %.2f m); %lld check samples -> saved %s\n",
         photo, numFrames, cameras.size(), startPoints.size(), outlines, numMoving, numObjects,
         photoMaskMargin, samples, argv[3]);
  return 0;
}
