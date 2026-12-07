#ifndef POINTWALK_GENERIC_OBJECT_MERGE_H
#define POINTWALK_GENERIC_OBJECT_MERGE_H

// Host only: two tracks that are one thing (a truck and what it tows, labelled as two boxes) made into one object.

#include <algorithm>   // sort, min, max, stable_sort
#include <cmath>
#include <map>
#include <numeric>     // iota
#include <vector>
#include "geometry.h"     // Transform, applyTransform, composeTransforms, invertTransform
#include "objectfile.h"   // ObjectSet

// ===== Merging two tracks =====

struct MergeReport {
  int framesTogether;   // frames with an entry of both tracks
  float spread;         // metres: the most the second box's centre strays from its usual place in the first's frame
};

// Track b joins track a: one box (in a's frame) around both, both shapes' dots, a's path with the centre moved to
// the new box's. b sits where it usually does in a's frame (the median over shared frames). False, nothing changed, if they share no frame.
inline bool mergeTracks(ObjectSet& set, int a, int b, MergeReport& report) {
  report = {0, 0.0f};
  const int numTracks = static_cast<int>(set.tracks.size());
  if (a < 0 || b < 0 || a >= numTracks || b >= numTracks || a == b) return false;
  const ObjectTrack& trackA = set.tracks[a];
  const ObjectTrack& trackB = set.tracks[b];

  // b's box in a's frame, at every frame both were seen.
  std::map<int, int> entryOfFrameA;
  for (size_t i = 0; i < trackA.entries.size(); i++) entryOfFrameA[trackA.entries[i].frame] = static_cast<int>(i);
  std::vector<Transform> bToA;
  std::vector<int> stepInA(trackB.entries.size(), -1);   // per entry of b: a's entry of the same frame
  for (size_t i = 0; i < trackB.entries.size(); i++) {
    const auto found = entryOfFrameA.find(trackB.entries[i].frame);
    if (found == entryOfFrameA.end()) continue;
    stepInA[i] = found->second;
    Transform worldToA, relative;
    invertTransform(trackA.entries[found->second].boxToWorld, worldToA);
    composeTransforms(trackB.entries[i].boxToWorld, worldToA, relative);
    bToA.push_back(relative);
  }
  if (bToA.empty()) return false;
  report.framesTogether = static_cast<int>(bToA.size());

  // The usual place: the shared frame whose centre is nearest the median centre.
  float median[3];
  std::vector<float> values(bToA.size());
  for (int axis = 0; axis < 3; axis++) {
    for (size_t i = 0; i < bToA.size(); i++) values[i] = bToA[i].t[axis];
    std::sort(values.begin(), values.end());
    const size_t mid = values.size() / 2;
    median[axis] = values.size() % 2 == 1 ? values[mid] : 0.5f * (values[mid - 1] + values[mid]);
  }
  size_t usual = 0;
  float usualDistance = 0.0f;
  for (size_t i = 0; i < bToA.size(); i++) {
    const float dx = bToA[i].t[0] - median[0], dy = bToA[i].t[1] - median[1], dz = bToA[i].t[2] - median[2];
    const float distance = sqrtf(dx * dx + dy * dy + dz * dz);
    if (i == 0 || distance < usualDistance) { usual = i; usualDistance = distance; }
    report.spread = std::max(report.spread, distance);
  }
  const Transform place = bToA[usual];

  // The box around a's box and b's 8 corners, in a's frame.
  const ObjectShape& shapeA = set.shapes[trackA.shape];
  const ObjectShape& shapeB = set.shapes[trackB.shape];
  float low[3], high[3];
  for (int axis = 0; axis < 3; axis++) { low[axis] = -shapeA.halfSize[axis]; high[axis] = shapeA.halfSize[axis]; }
  for (int corner = 0; corner < 8; corner++) {
    float p[3];
    applyTransform((corner & 1 ? 1.0f : -1.0f) * shapeB.halfSize[0], (corner & 2 ? 1.0f : -1.0f) * shapeB.halfSize[1],
                   (corner & 4 ? 1.0f : -1.0f) * shapeB.halfSize[2], place, p[0], p[1], p[2]);
    for (int axis = 0; axis < 3; axis++) { low[axis] = std::min(low[axis], p[axis]); high[axis] = std::max(high[axis], p[axis]); }
  }
  float centre[3];   // the new box's centre in a's frame
  ObjectShape merged;
  merged.type = shapeA.type;
  merged.name = shapeA.name;
  for (int axis = 0; axis < 3; axis++) {
    centre[axis] = 0.5f * (low[axis] + high[axis]);
    merged.halfSize[axis] = 0.5f * (high[axis] - low[axis]);
  }

  // The dots of both in the new box's frame. A dot of b whose entry has no frame in a takes the nearest earlier one.
  for (size_t i = 0; i < shapeA.dots.size(); i++) {
    merged.dots.push_back({shapeA.dots[i].x - centre[0], shapeA.dots[i].y - centre[1], shapeA.dots[i].z - centre[2]});
    merged.colors.push_back(shapeA.colors[i]);
    merged.steps.push_back(shapeA.steps[i]);
  }
  int lastStep = 0;
  for (size_t i = 0; i < stepInA.size(); i++) {
    if (stepInA[i] >= 0) lastStep = stepInA[i];
    else stepInA[i] = lastStep;
  }
  for (size_t i = 0; i < shapeB.dots.size(); i++) {
    Point p;
    applyTransform(shapeB.dots[i].x, shapeB.dots[i].y, shapeB.dots[i].z, place, p.x, p.y, p.z);
    merged.dots.push_back({p.x - centre[0], p.y - centre[1], p.z - centre[2]});
    merged.colors.push_back(shapeB.colors[i]);
    const int step = shapeB.steps[i];
    merged.steps.push_back(step >= 0 && step < static_cast<int>(stepInA.size()) ? stepInA[step] : 0);
  }
  std::vector<size_t> order(merged.dots.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return merged.steps[x] < merged.steps[y]; });
  ObjectShape sorted = merged;
  for (size_t i = 0; i < order.size(); i++) {
    sorted.dots[i] = merged.dots[order[i]];
    sorted.colors[i] = merged.colors[order[i]];
    sorted.steps[i] = merged.steps[order[i]];
  }

  // a's path, with each centre moved to the new box's centre.
  ObjectTrack mergedTrack = trackA;
  for (PathEntry& e : mergedTrack.entries) {
    float moved[3];
    applyTransform(centre[0], centre[1], centre[2], e.boxToWorld, moved[0], moved[1], moved[2]);
    for (int axis = 0; axis < 3; axis++) e.boxToWorld.t[axis] = moved[axis];
  }

  // Rebuild the set: a gets the merged shape, b goes, shapes no track uses go.
  ObjectSet out;
  std::map<int, int> newShapeOf;
  for (int k = 0; k < numTracks; k++) {
    if (k == b) continue;
    ObjectTrack track = k == a ? mergedTrack : set.tracks[k];
    if (k == a) {
      out.shapes.push_back(sorted);
      track.shape = static_cast<int>(out.shapes.size()) - 1;
    } else {
      const int old = track.shape;
      if (!newShapeOf.count(old)) {
        out.shapes.push_back(set.shapes[old]);
        newShapeOf[old] = static_cast<int>(out.shapes.size()) - 1;
      }
      track.shape = newShapeOf[old];
    }
    out.tracks.push_back(track);
  }
  set = out;
  return true;
}

#endif
