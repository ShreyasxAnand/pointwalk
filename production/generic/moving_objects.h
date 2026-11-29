#ifndef POINTWALK_GENERIC_MOVING_OBJECTS_H
#define POINTWALK_GENERIC_MOVING_OBJECTS_H

// Which labelled objects move during a drive. Host only (CPU), plain C++.

#include <cmath>       // sqrtf
#include <cstdio>      // fprintf
#include <vector>
#include "geometry.h"  // ObjectBox, Transform, invertTransform, composeTransforms

// ===== Step 9: static scene, drop dots inside moving objects' boxes =====

// An object moves if its box centre, in the world frame, gets more than this
// (metres) from its first centre. Parked cars' labels jitter by about 0.1 m.
const float movingObjectMinTravel = 0.5f;

// Which objects move.
// In:  boxesOfFrame[f]: frame f's object boxes (vehicle frame of f);
//      vehicleToWorldOfFrame[f]: frame f's pose, one per frame;
//      numObjects: object numbers run 0 .. numObjects - 1; minTravel (metres).
// Out: moving[n]: true if object n's world centre gets more than minTravel
//      from its centre in the earliest frame it is seen in;
//      travel[n]: that largest distance (metres; 0 for an object seen once or never).
//      false, with a message, if the frame counts differ, numObjects is
//      negative or a box's object number is outside 0 .. numObjects - 1;
//      moving and travel are then not changed.
inline bool findMovingObjects(const std::vector<std::vector<ObjectBox>>& boxesOfFrame,
                              const std::vector<Transform>& vehicleToWorldOfFrame,
                              int numObjects, float minTravel,
                              std::vector<bool>& moving, std::vector<float>& travel) {
  if (boxesOfFrame.size() != vehicleToWorldOfFrame.size()) {
    fprintf(stderr, "findMovingObjects: %zu frames of boxes but %zu poses\n",
            boxesOfFrame.size(), vehicleToWorldOfFrame.size());
    return false;
  }
  if (numObjects < 0) {
    fprintf(stderr, "findMovingObjects: numObjects is %d\n", numObjects);
    return false;
  }
  for (size_t f = 0; f < boxesOfFrame.size(); f++)
    for (const ObjectBox& box : boxesOfFrame[f])
      if (box.object < 0 || box.object >= numObjects) {
        fprintf(stderr, "findMovingObjects: frame %zu has object number %d, numObjects is %d\n",
                f, box.object, numObjects);
        return false;
      }

  std::vector<bool> seen(numObjects, false);
  std::vector<float> first(3 * static_cast<size_t>(numObjects), 0.0f);   // first world centre, x y z
  std::vector<float> farthest(numObjects, 0.0f);
  for (size_t f = 0; f < boxesOfFrame.size(); f++) {   // frames in time order: the first seen is the earliest
    for (const ObjectBox& box : boxesOfFrame[f]) {
      // Box -> vehicle -> world; the box centre in the world is that transform's t.
      Transform boxToVehicle, boxToWorld;
      invertTransform(box.vehicleToBox, boxToVehicle);
      composeTransforms(boxToVehicle, vehicleToWorldOfFrame[f], boxToWorld);
      const float* c = boxToWorld.t;
      float* c0 = &first[3 * static_cast<size_t>(box.object)];
      if (!seen[box.object]) {
        seen[box.object] = true;
        c0[0] = c[0];
        c0[1] = c[1];
        c0[2] = c[2];
        continue;
      }
      const float dx = c[0] - c0[0], dy = c[1] - c0[1], dz = c[2] - c0[2];
      const float d = sqrtf(dx * dx + dy * dy + dz * dz);
      if (d > farthest[box.object]) farthest[box.object] = d;
    }
  }

  moving.assign(numObjects, false);
  for (int n = 0; n < numObjects; n++) moving[n] = farthest[n] > minTravel;
  travel.swap(farthest);
  return true;
}

// One frame's boxes, moving objects only.
// In:  boxes (one frame), moving (from findMovingObjects; every box's object
//      number must be inside it).
// Out: kept: the boxes whose object moves, in the same order.
inline void keepMovingBoxes(const std::vector<ObjectBox>& boxes, const std::vector<bool>& moving,
                            std::vector<ObjectBox>& kept) {
  kept.clear();
  for (const ObjectBox& box : boxes)
    if (moving[box.object]) kept.push_back(box);
}

#endif
