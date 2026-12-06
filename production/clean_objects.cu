// An objects file -> the same objects without their dots at road height (host only, no kernel).
// Usage: clean_objects <objects file> <ground file> <output objects file>

#include <cstdio>
#include <vector>
#include "generic/color.h"           // Color
#include "generic/ground.h"          // GroundDotSettings
#include "generic/groundfile.h"      // readGround
#include "generic/objectfile.h"      // ObjectSet, readObjects, writeObjects
#include "generic/object_ground.h"   // objectDotsOffGround

int main(int argc, char** argv) {
  if (argc != 4) {
    fprintf(stderr, "usage: %s <objects file> <ground file> <output objects file>\n", argv[0]);
    return 1;
  }
  ObjectSet set;
  if (!readObjects(argv[1], set)) return 1;
  HeightGrid grid = {};
  std::vector<float> heights;
  std::vector<Color> cellColors;
  if (!readGround(argv[2], grid, heights, cellColors)) return 1;

  const float band = GroundDotSettings().band;
  const char* typeNames[5] = {"unknown", "vehicle", "pedestrian", "sign", "cyclist"};
  long long before[5] = {0}, after[5] = {0};
  for (const ObjectShape& s : set.shapes) before[s.type >= 0 && s.type <= 4 ? s.type : 0] += static_cast<long long>(s.dots.size());
  const size_t removed = objectDotsOffGround(set, heights, grid, band);
  for (const ObjectShape& s : set.shapes) after[s.type >= 0 && s.type <= 4 ? s.type : 0] += static_cast<long long>(s.dots.size());

  long long total = 0;
  for (int t = 0; t < 5; t++) total += before[t];
  printf("object dots under the ground or within %g m above it: %zu of %lld removed, %lld kept\n",
         band, removed, total, total - static_cast<long long>(removed));
  for (int t = 0; t < 5; t++)
    if (before[t] > 0) printf("  %-10s %9lld -> %9lld dots\n", typeNames[t], before[t], after[t]);
  if (!writeObjects(argv[3], set)) return 1;
  printf("wrote %s\n", argv[3]);
  return 0;
}
