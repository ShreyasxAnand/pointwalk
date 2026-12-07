// Gives every dot of one track's shape one colour, to mark an object in a picture.
// Usage: color_object <objects file> <objects file out> <track> <r> <g> <b>   (colours 0..255)

#include <cstdio>
#include <cstdlib>
#include "generic/objectfile.h"   // readObjects, writeObjects

int main(int argc, char** argv) {
  if (argc != 7) {
    fprintf(stderr, "usage: %s <objects file> <objects file out> <track> <r> <g> <b>\n", argv[0]);
    return 1;
  }
  ObjectSet set;
  if (!readObjects(argv[1], set)) return 1;
  const int track = atoi(argv[3]);
  if (track < 0 || track >= static_cast<int>(set.tracks.size())) {
    fprintf(stderr, "track %d does not exist\n", track);
    return 1;
  }
  ObjectShape& shape = set.shapes[set.tracks[track].shape];
  int sharedBy = 0;
  for (const ObjectTrack& t : set.tracks) sharedBy += t.shape == set.tracks[track].shape;
  for (Color& c : shape.colors) {
    c.r = static_cast<unsigned char>(atoi(argv[4]));
    c.g = static_cast<unsigned char>(atoi(argv[5]));
    c.b = static_cast<unsigned char>(atoi(argv[6]));
  }
  printf("track %d: %zu dots coloured (%d, %d, %d); its shape is used by %d track(s)\n", track, shape.colors.size(),
         atoi(argv[4]), atoi(argv[5]), atoi(argv[6]), sharedBy);
  return writeObjects(argv[2], set) ? 0 : 1;
}
