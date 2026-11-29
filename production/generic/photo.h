#ifndef POINTWALK_GENERIC_PHOTO_H
#define POINTWALK_GENERIC_PHOTO_H

#include <vector>
#include "color.h"   // Color

// ===== Step 10: colour each dot from the camera photos =====

// One camera's photo at one frame, already decoded.
struct Photo {
  int width, height;           // pixels
  std::vector<Color> pixels;   // width * height colours, row by row:
                               // pixel (col, row) at row * width + col, row 0 at the top
};

// Where a reference (the dataset itself) says a range-image box lands in a photo.
struct ReferencePixel {
  int camera;    // index into the drive's camera list; -1: no camera
  float u, v;    // column and row, pixels
};

#endif
