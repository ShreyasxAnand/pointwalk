// One camera of the recording vehicle -> a ride camera file: its lens scaled to a picture width and
// where it sits in the ego's box (add_ego). Usage: ego_camera <converted folder> <out file> [camera 1-5] [width]

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "generic/ridecamerafile.h"     // writeRideCamera
#include "waymo/waymofile.h"            // readWaymoCameraCalibration
#include "adapters/waymo_adapter.h"     // waymoEgoCamera

int main(int argc, char** argv) {
  if (argc < 3 || argc > 5) {
    fprintf(stderr, "usage: %s <converted folder> <out file> [camera 1-5, default 1 (front)] [width, default 640]\n", argv[0]);
    return 1;
  }
  const int camera = argc >= 4 ? atoi(argv[3]) : 1;
  const int width = argc >= 5 ? atoi(argv[4]) : 640;
  if (width < 16 || width > 8192) {
    fprintf(stderr, "width %d: must be 16 to 8192\n", width);
    return 1;
  }
  const std::string path = std::string(argv[1]) + "/camera_calibration.bin";
  std::vector<WaymoCameraCalibration> cals;
  if (!readWaymoCameraCalibration(path.c_str(), cals)) return 1;
  for (const WaymoCameraCalibration& cal : cals) {
    if (cal.camera != camera) continue;
    CameraModel lens;
    Transform boxToCamera;
    waymoEgoCamera(cal, width, lens, boxToCamera);
    if (!writeRideCamera(argv[2], lens, boxToCamera)) return 1;
    printf("camera %d: %d x %d -> %d x %d, fx %.3f fy %.3f cx %.3f cy %.3f\n", camera, cal.width, cal.height,
           lens.width, lens.height, lens.fx, lens.fy, lens.cx, lens.cy);
    printf("camera in the ego box (right, down, ahead of the box centre): %.3f %.3f %.3f m\n",
           -(boxToCamera.R[0][0] * boxToCamera.t[0] + boxToCamera.R[1][0] * boxToCamera.t[1] + boxToCamera.R[2][0] * boxToCamera.t[2]),
           -(boxToCamera.R[0][1] * boxToCamera.t[0] + boxToCamera.R[1][1] * boxToCamera.t[1] + boxToCamera.R[2][1] * boxToCamera.t[2]),
           -(boxToCamera.R[0][2] * boxToCamera.t[0] + boxToCamera.R[1][2] * boxToCamera.t[1] + boxToCamera.R[2][2] * boxToCamera.t[2]));
    printf("saved %s\n", argv[2]);
    return 0;
  }
  fprintf(stderr, "%s: no camera %d\n", path.c_str(), camera);
  return 1;
}
