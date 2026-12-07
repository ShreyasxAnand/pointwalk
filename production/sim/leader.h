#ifndef POINTWALK_SIM_LEADER_H
#define POINTWALK_SIM_LEADER_H

// Who a car following its path has in front of it. There are no lanes: "in front" is on the car's own path.

#include <vector>
#include "../generic/geometry.h"     // GroundBox, boxesTouch
#include "../generic/objectfile.h"   // PathEntry, ObjectShape
#include "../generic/worldstate.h"   // groundBoxOf
#include "paths.h"                   // poseAtDistance

// ===== Road users =====

// Anything a car can run into, at one moment: its box and its velocity on the ground (world x-z, m/s).
struct RoadUser {
  GroundBox box;
  float vx, vz;
};

// ===== The leader =====

struct Leader {
  int index;     // into the road users given, -1 = nobody
  float gap;     // metres the car can still go along its path before touching it
  float speed;   // the leader's m/s along the car's path where they would touch, never below 0
};

// The car's box (halfSize: width, height, length halves) at s metres along its path. False past the end.
inline bool boxOnPath(const PathEntry* entries, const float* distances, int numEntries, const float halfSize[3],
                      float s, GroundBox& box) {
  PathEntry entry = PathEntry();
  if (!poseAtDistance(entries, distances, numEntries, s, entry.boxToWorld)) return false;
  ObjectShape shape;
  for (int i = 0; i < 3; i++) shape.halfSize[i] = halfSize[i];
  box = groundBoxOf(entry, shape);
  return true;
}

// Moves the car's box forward from s in steps of `stride` metres, up to lookAhead: the first road user it
// touches. Users touching the car where it is now are left out (not ahead). Gap is right to one stride.
inline Leader leaderOnPath(const PathEntry* entries, const float* distances, int numEntries, const float halfSize[3],
                           float s, const RoadUser* others, int numOthers, float lookAhead, float stride) {
  Leader none = {-1, 0.0f, 0.0f};
  GroundBox box;
  if (!boxOnPath(entries, distances, numEntries, halfSize, s, box)) return none;
  std::vector<char> touchingNow(numOthers > 0 ? numOthers : 0, 0);
  for (int k = 0; k < numOthers; k++) touchingNow[k] = boxesTouch(box, others[k].box);
  for (float ahead = stride; ahead <= lookAhead; ahead += stride) {
    if (!boxOnPath(entries, distances, numEntries, halfSize, s + ahead, box)) return none;
    for (int k = 0; k < numOthers; k++) {
      if (touchingNow[k] || !boxesTouch(box, others[k].box)) continue;
      const float along = others[k].vx * box.dirX + others[k].vz * box.dirZ;
      return {k, ahead - stride, along > 0.0f ? along : 0.0f};
    }
  }
  return none;
}

#endif
