// Two tracks of an objects file that are one thing become one object (generic/object_merge.h mergeTracks).
// Usage: merge_objects <objects file> <objects file out> <track a> <track b>   (a's path is kept; tracks after b move down by one)

#include <cstdio>
#include <cstdlib>
#include "generic/object_merge.h"   // mergeTracks
#include "generic/objectfile.h"     // readObjects, writeObjects

int main(int argc, char** argv) {
  if (argc != 5) {
    fprintf(stderr, "usage: %s <objects file> <objects file out> <track a> <track b>\n", argv[0]);
    return 1;
  }
  ObjectSet set;
  if (!readObjects(argv[1], set)) return 1;
  const int a = atoi(argv[3]), b = atoi(argv[4]);
  const size_t tracksBefore = set.tracks.size();
  MergeReport report;
  if (!mergeTracks(set, a, b, report)) {
    fprintf(stderr, "tracks %d and %d cannot be merged: one does not exist, they are the same, or they share no frame\n", a, b);
    return 1;
  }
  const int merged = a < b ? a : a - 1;   // where a is now
  const ObjectShape& shape = set.shapes[set.tracks[merged].shape];
  printf("tracks %d and %d: seen together in %d frames; the second strays at most %.2f m from its usual place\n", a, b,
         report.framesTogether, report.spread);
  printf("now track %d: box %.2f m long, %.2f m wide, %.2f m high, %zu dots, %zu path entries; %zu tracks (was %zu)\n", merged,
         2 * shape.halfSize[2], 2 * shape.halfSize[0], 2 * shape.halfSize[1], shape.dots.size(), set.tracks[merged].entries.size(),
         set.tracks.size(), tracksBefore);
  return writeObjects(argv[2], set) ? 0 : 1;
}
