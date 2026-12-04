#ifndef IMAGE_H
#define IMAGE_H

// Colours and the colour image file. Plain C++, no CUDA in here.

#include <cstdio>

// Dev uses production's Color, so the two never clash in one program.
#include "../production_1eb4124/generic/color.h"   // Color: red, green, blue, each 0 to 255

// Save W x H colours as a .ppm picture (row 0 is the top row).
// Returns false if the file could not be opened.
inline bool writePPM(const char* path, const Color* pixels, int W, int H) {
  FILE* f = fopen(path, "wb");
  if (!f) return false;
  fprintf(f, "P6\n%d %d\n255\n", W, H);
  fwrite(pixels, sizeof(Color), (size_t)W * H, f);
  fclose(f);
  return true;
}

// Save W x H grey values (0 = black, 255 = white) as a .pgm picture (row 0 is
// the top row). Returns false if the file could not be opened.
inline bool writePGM(const char* path, const unsigned char* gray, int W, int H) {
  FILE* f = fopen(path, "wb");
  if (!f) return false;
  fprintf(f, "P5\n%d %d\n255\n", W, H);
  fwrite(gray, 1, (size_t)W * H, f);
  fclose(f);
  return true;
}

#endif
