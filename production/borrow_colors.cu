// Dots no photo coloured (grey) take the colour of a photo-coloured dot within borrowColorRadius (host only).
// Usage: borrow_colors --cloud <point-cloud file> <output file> | --objects <objects file> <output file>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#include "generic/borrow_color.h"   // borrowColors, isGrey, borrowColorRadius
#include "generic/objectfile.h"     // ObjectSet, readObjects, writeObjects, objectChangesForm
#include "generic/pointcloud.h"     // readPointCloud, writePointCloud

int main(int argc, char** argv) {
  const bool cloud = argc == 4 && strcmp(argv[1], "--cloud") == 0;
  const bool objects = argc == 4 && strcmp(argv[1], "--objects") == 0;
  if (!cloud && !objects) {
    fprintf(stderr, "usage: %s --cloud <point-cloud file> <output file> | --objects <objects file> <output file>\n", argv[0]);
    return 1;
  }
  const auto start = std::chrono::steady_clock::now();
  long long dots = 0, greyBefore = 0, changed = 0;
  if (cloud) {
    std::vector<Point> pts;
    std::vector<Color> colors;
    if (!readPointCloud(argv[2], pts, colors)) return 1;
    dots = static_cast<long long>(pts.size());
    for (Color c : colors) greyBefore += isGrey(c);
    changed = static_cast<long long>(borrowColors(pts, colors, borrowColorRadius));
    if (!writePointCloud(argv[3], pts, colors)) return 1;
  } else {
    // Each shape on its own, in its box frame. A shape that changes form is skipped: its steps do not line up.
    ObjectSet set;
    if (!readObjects(argv[2], set)) return 1;
    for (ObjectShape& shape : set.shapes) {
      if (objectChangesForm(shape.type)) continue;
      dots += static_cast<long long>(shape.dots.size());
      for (Color c : shape.colors) greyBefore += isGrey(c);
      changed += static_cast<long long>(borrowColors(shape.dots, shape.colors, borrowColorRadius));
    }
    if (!writeObjects(argv[3], set)) return 1;
  }
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  printf("%s: %lld dots; grey before: %lld (%.1f%%); given a colour from within %g m: %lld; grey after: %lld (%.1f%%)\n",
         cloud ? "cloud" : "objects (shapes that keep their form)", dots, greyBefore,
         dots ? 100.0 * greyBefore / dots : 0.0, borrowColorRadius, changed, greyBefore - changed,
         dots ? 100.0 * (greyBefore - changed) / dots : 0.0);
  printf("time: %.0f ms with reading and writing\n", ms);
  printf("wrote %s\n", argv[3]);
  return 0;
}
