#ifndef POINTWALK_GENERIC_RIDECAMERAFILE_H
#define POINTWALK_GENERIC_RIDECAMERAFILE_H

// Ride camera file, text: "PWRIDECAM1 width height fx fy cx cy", then the 12 numbers of box -> camera
// (R row by row, then t). Box: the ego's box frame. Both functions print path and reason on failure.

#include <cstdio>
#include <cstring>
#include "geometry.h"   // CameraModel, Transform

inline bool writeRideCamera(const char* path, const CameraModel& lens, const Transform& boxToCamera) {
  FILE* f = fopen(path, "w");
  if (!f) {
    fprintf(stderr, "%s: cannot open for writing\n", path);
    return false;
  }
  fprintf(f, "PWRIDECAM1 %d %d %.9g %.9g %.9g %.9g\n", lens.width, lens.height, lens.fx, lens.fy, lens.cx, lens.cy);
  for (int i = 0; i < 3; i++)
    fprintf(f, "%.9g %.9g %.9g\n", boxToCamera.R[i][0], boxToCamera.R[i][1], boxToCamera.R[i][2]);
  fprintf(f, "%.9g %.9g %.9g\n", boxToCamera.t[0], boxToCamera.t[1], boxToCamera.t[2]);
  const bool ok = fclose(f) == 0;
  if (!ok) fprintf(stderr, "%s: write failed\n", path);
  return ok;
}

// lens.toCamera is not touched. Sizes must be 1 to 8192 pixels and focal lengths positive.
inline bool readRideCamera(const char* path, CameraModel& lens, Transform& boxToCamera) {
  FILE* f = fopen(path, "r");
  if (!f) {
    fprintf(stderr, "%s: cannot open for reading\n", path);
    return false;
  }
  char label[16] = {0};
  CameraModel in = lens;
  Transform t;
  bool ok = fscanf(f, "%15s %d %d %f %f %f %f", label, &in.width, &in.height, &in.fx, &in.fy, &in.cx, &in.cy) == 7
         && strcmp(label, "PWRIDECAM1") == 0;
  for (int i = 0; ok && i < 3; i++) ok = fscanf(f, "%f %f %f", &t.R[i][0], &t.R[i][1], &t.R[i][2]) == 3;
  ok = ok && fscanf(f, "%f %f %f", &t.t[0], &t.t[1], &t.t[2]) == 3;
  fclose(f);
  ok = ok && in.width >= 1 && in.width <= 8192 && in.height >= 1 && in.height <= 8192 && in.fx > 0 && in.fy > 0;
  if (!ok) {
    fprintf(stderr, "%s: not a ride camera file\n", path);
    return false;
  }
  lens = in;
  boxToCamera = t;
  return true;
}

#endif
