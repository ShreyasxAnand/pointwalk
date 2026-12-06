// Appends our own vehicle to an objects file as one more track (type objectEgo, no dots): one path entry
// per converted frame, with split_objects' frames, times and world origin.
// Usage: add_ego <converted folder> <objects file in> <objects file out>

#include <cstdio>
#include <string>
#include <vector>
#include "generic/objectfile.h"         // ObjectSet, readObjects, writeObjects
#include "generic/geometry.h"           // Transform, ObjectBox, boxToWorld, objectEgo
#include "adapters/waymo_frame.h"       // loadWaymoPoses, waymoPositionOf, waymoFrameExists
#include "adapters/waymo_adapter.h"     // waymoVehicleToWorld, waymoEgoShape

const int topLaser = 1;   // split_objects splits the frames this laser has

int main(int argc, char** argv) {
  if (argc != 4) {
    fprintf(stderr, "usage: %s <converted folder> <objects file in> <objects file out>\n", argv[0]);
    return 1;
  }
  const std::string folder = argv[1];
  ObjectSet set;
  if (!readObjects(argv[2], set)) return 1;
  for (const ObjectShape& s : set.shapes)
    if (s.type == objectEgo) {
      fprintf(stderr, "%s: already has our own vehicle\n", argv[2]);
      return 1;
    }

  std::vector<WaymoPose> poses;
  if (!loadWaymoPoses(folder.c_str(), poses)) return 1;
  double origin[3];
  waymoPositionOf(poses[0], origin);
  ObjectBox egoBox;
  waymoEgoShape(egoBox);

  ObjectShape shape;
  shape.type = objectEgo;
  shape.name = "ego";
  for (int a = 0; a < 3; a++) shape.halfSize[a] = egoBox.halfSize[a];
  ObjectTrack track;
  track.shape = static_cast<int>(set.shapes.size());
  for (int frame = 0; frame < static_cast<int>(poses.size()); frame++) {
    if (!waymoFrameExists(folder.c_str(), frame, topLaser)) continue;
    Transform vehicleToWorld;
    waymoVehicleToWorld(poses[frame], origin, vehicleToWorld);
    PathEntry entry;
    entry.frame = frame;
    entry.time = static_cast<double>(poses[frame].timestamp - poses[0].timestamp) / 1e6;
    boxToWorld(egoBox, vehicleToWorld, entry.boxToWorld);
    track.entries.push_back(entry);
  }
  if (track.entries.empty()) {
    fprintf(stderr, "%s: no converted frame\n", folder.c_str());
    return 1;
  }

  // The other objects' last entry time, to compare with ours.
  double lastObjectTime = 0.0;
  for (const ObjectTrack& t : set.tracks)
    if (!t.entries.empty() && t.entries.back().time > lastObjectTime) lastObjectTime = t.entries.back().time;

  set.shapes.push_back(shape);
  set.tracks.push_back(track);
  if (!writeObjects(argv[3], set)) return 1;

  const PathEntry& first = track.entries.front();
  const PathEntry& last = track.entries.back();
  const float dx = last.boxToWorld.t[0] - first.boxToWorld.t[0], dz = last.boxToWorld.t[2] - first.boxToWorld.t[2];
  printf("ego: %zu path entries of %zu frames, %.3f to %.3f s (other objects end at %.3f s)\n", track.entries.size(),
         poses.size(), first.time, last.time, lastObjectTime);
  printf("ego: box centre at the first entry (%.3f, %.3f, %.3f) m, start to end %.1f m in x-z\n",
         first.boxToWorld.t[0], first.boxToWorld.t[1], first.boxToWorld.t[2], sqrtf(dx * dx + dz * dz));
  printf("saved %s (%zu tracks)\n", argv[3], set.tracks.size());
  return 0;
}
