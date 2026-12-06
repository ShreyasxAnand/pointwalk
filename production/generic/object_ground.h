#ifndef POINTWALK_GENERIC_OBJECT_GROUND_H
#define POINTWALK_GENERIC_OBJECT_GROUND_H

// Host only: objects against the ground's height grid.

#include <vector>
#include "geometry.h"     // HeightGrid, groundYAt, applyTransform
#include "objectfile.h"   // ObjectSet

// Remove each tracked shape's dots that are under the ground or within band (metres) above it, placed by
// the track entry of the dot's step. Dots with no ground under them or no entry stay. Returns how many went.
inline size_t objectDotsOffGround(ObjectSet& set, const std::vector<float>& heights, const HeightGrid& grid,
                                  float band) {
  size_t removed = 0;
  std::vector<char> done(set.shapes.size(), 0);   // a shape is cleaned once, by its first track
  for (const ObjectTrack& track : set.tracks) {
    if (track.shape < 0 || static_cast<size_t>(track.shape) >= set.shapes.size() || done[track.shape]) continue;
    done[track.shape] = 1;
    ObjectShape& shape = set.shapes[track.shape];
    size_t kept = 0;
    for (size_t i = 0; i < shape.dots.size(); i++) {
      const int step = shape.steps[i];
      bool isGround = false;
      if (step >= 0 && static_cast<size_t>(step) < track.entries.size()) {
        float x, y, z, groundY;
        applyTransform(shape.dots[i].x, shape.dots[i].y, shape.dots[i].z, track.entries[step].boxToWorld, x, y, z);
        isGround = groundYAt(heights.data(), grid, x, z, groundY) && groundY - y <= band;   // y is down
      }
      if (isGround) continue;
      shape.dots[kept] = shape.dots[i];
      shape.colors[kept] = shape.colors[i];
      shape.steps[kept] = shape.steps[i];
      kept++;
    }
    removed += shape.dots.size() - kept;
    shape.dots.resize(kept);
    shape.colors.resize(kept);
    shape.steps.resize(kept);
  }
  return removed;
}

#endif
