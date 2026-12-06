// An objects file -> the same objects with every vehicle's better seen side mirrored onto its other side
// (host only, no kernel). Usage: mirror_objects <objects file> <output objects file>

#include <cstdio>
#include "generic/objectfile.h"      // ObjectSet, readObjects, writeObjects
#include "generic/object_mirror.h"   // mirrorVehicleDots

int main(int argc, char** argv) {
  if (argc != 3) {
    fprintf(stderr, "usage: %s <objects file> <output objects file>\n", argv[0]);
    return 1;
  }
  ObjectSet set;
  if (!readObjects(argv[1], set)) return 1;
  long long before = 0, after = 0;
  for (const ObjectShape& s : set.shapes) before += s.type == objectVehicle ? static_cast<long long>(s.dots.size()) : 0;
  const MirrorCounts counts = mirrorVehicleDots(set);
  for (const ObjectShape& s : set.shapes) after += s.type == objectVehicle ? static_cast<long long>(s.dots.size()) : 0;
  printf("vehicles mirrored: %d; dots of the thinner half removed: %lld; mirror images added: %lld\n",
         counts.vehicles, counts.removed, counts.added);
  printf("vehicle dots: %lld -> %lld\n", before, after);
  if (!writeObjects(argv[2], set)) return 1;
  printf("wrote %s\n", argv[2]);
  return 0;
}
