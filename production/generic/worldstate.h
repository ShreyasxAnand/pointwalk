#ifndef POINTWALK_GENERIC_WORLDSTATE_H
#define POINTWALK_GENERIC_WORLDSTATE_H

// Host only: where each object is at one moment of the sim clock.

#include <algorithm>   // sort
#include <cmath>       // atan2f, sqrtf
#include <utility>     // pair
#include <vector>
#include "geometry.h"     // ObjectOnPicture, composeTransforms, applyTransform, Pose, GroundBox, boxesTouch
#include "objectfile.h"   // PathEntry, ObjectSet, objectChangesForm

// ===== Path lookup =====

// Index of the entry nearest in time to `time` (seconds); a tie goes to the earlier entry.
// -1 if there are no entries, or time is before the first entry or after the last.
inline int pathEntryAt(const PathEntry* entries, int numEntries, double time) {
  if (numEntries <= 0) return -1;
  if (time < entries[0].time || time > entries[numEntries - 1].time) return -1;
  int best = 0;
  double bestGap = time - entries[0].time;   // seconds between the clock and the best entry, never negative
  for (int i = 1; i < numEntries; ++i) {
    const double gap = entries[i].time > time ? entries[i].time - time : time - entries[i].time;
    if (gap < bestGap) {
      best = i;
      bestGap = gap;
    }
  }
  return best;
}

// ===== Parked objects =====

// A path is parked if its box centre (world) ends under parkedMaxEndToEnd metres from where it
// started and never gets parkedMaxExcursion metres or more from there.
const float parkedMaxEndToEnd = 0.5f;
const float parkedMaxExcursion = 0.6f;

// True for a vehicle's or a sign's path that is parked (see above). False for any other type and for no entries.
inline bool pathIsParked(const PathEntry* entries, int numEntries, int type) {
  if (type != objectVehicle && type != objectSign) return false;
  if (numEntries <= 0) return false;
  const float* first = entries[0].boxToWorld.t;   // the first box centre, world, metres
  float endToEnd2 = 0.0f;                         // squared distance, first centre to last
  for (int i = 0; i < numEntries; ++i) {
    const float* centre = entries[i].boxToWorld.t;
    const float dx = centre[0] - first[0], dy = centre[1] - first[1], dz = centre[2] - first[2];
    const float distance2 = dx * dx + dy * dy + dz * dz;
    if (distance2 >= parkedMaxExcursion * parkedMaxExcursion) return false;
    endToEnd2 = distance2;
  }
  return endToEnd2 < parkedMaxEndToEnd * parkedMaxEndToEnd;
}

// Index of the entry whose box centre is nearest the median centre (the median of x, of y and of z,
// each on its own); a tie goes to the earlier entry. -1 for no entries.
inline int pathMedianEntry(const PathEntry* entries, int numEntries) {
  if (numEntries <= 0) return -1;
  float median[3];
  std::vector<float> values(numEntries);
  for (int a = 0; a < 3; a++) {
    for (int i = 0; i < numEntries; i++) values[i] = entries[i].boxToWorld.t[a];
    std::sort(values.begin(), values.end());
    const int mid = numEntries / 2;
    median[a] = numEntries % 2 == 1 ? values[mid] : 0.5f * (values[mid - 1] + values[mid]);
  }
  int best = 0;
  float bestDistance2 = 0.0f;
  for (int i = 0; i < numEntries; i++) {
    const float* centre = entries[i].boxToWorld.t;
    const float dx = centre[0] - median[0], dy = centre[1] - median[1], dz = centre[2] - median[2];
    const float distance2 = dx * dx + dy * dy + dz * dz;
    if (i == 0 || distance2 < bestDistance2) {
      best = i;
      bestDistance2 = distance2;
    }
  }
  return best;
}

// Per track: the entry a parked path stays at for the whole clock (pathMedianEntry), -1 if it is not parked.
inline std::vector<int> fixedEntries(const ObjectSet& set) {
  std::vector<int> fixed(set.tracks.size(), -1);
  for (size_t k = 0; k < set.tracks.size(); k++) {
    const ObjectTrack& track = set.tracks[k];
    const int numEntries = static_cast<int>(track.entries.size());
    if (pathIsParked(track.entries.data(), numEntries, set.shapes[track.shape].type))
      fixed[k] = pathMedianEntry(track.entries.data(), numEntries);
  }
  return fixed;
}

// ===== Objects at one clock time =====

// Per track, the entry shown at clock `time` (seconds), -1 if not present. fixed[k] >= 0 (fixedEntries):
// that entry at every time. Otherwise pathEntryAt's entry.
inline void objectEntriesAt(const ObjectSet& set, const std::vector<int>& fixed, double time, std::vector<int>& out) {
  out.assign(set.tracks.size(), -1);
  for (size_t k = 0; k < set.tracks.size(); k++) {
    const ObjectTrack& track = set.tracks[k];
    if (k < fixed.size() && fixed[k] >= 0) out[k] = fixed[k];
    else out[k] = pathEntryAt(track.entries.data(), static_cast<int>(track.entries.size()), time);
  }
}

// ===== Collisions =====

// One path entry of a shape as a GroundBox: centre, length axis (the box's z) in world x-z, half sizes,
// heights centre y +- half height (boxes are turned about the vertical only).
inline GroundBox groundBoxOf(const PathEntry& entry, const ObjectShape& shape) {
  const Transform& b = entry.boxToWorld;
  GroundBox g;
  g.x = b.t[0];
  g.z = b.t[2];
  const float length = sqrtf(b.R[0][2] * b.R[0][2] + b.R[2][2] * b.R[2][2]);
  g.dirX = length > 0.0f ? b.R[0][2] / length : 0.0f;
  g.dirZ = length > 0.0f ? b.R[2][2] / length : 1.0f;
  g.halfWidth = shape.halfSize[0];
  g.halfLength = shape.halfSize[2];
  g.yTop = b.t[1] - shape.halfSize[1];
  g.yBottom = b.t[1] + shape.halfSize[1];
  return g;
}

// Every pair of tracks (k1 < k2) whose boxes touch at the entries shown (objectEntriesAt; -1 = absent).
// Signs are left out.
inline void touchingPairs(const ObjectSet& set, const std::vector<int>& entries, std::vector<std::pair<int, int>>& out) {
  out.clear();
  std::vector<int> shown;
  std::vector<GroundBox> boxes;
  for (size_t k = 0; k < set.tracks.size(); k++) {
    if (entries[k] < 0) continue;
    const ObjectShape& shape = set.shapes[set.tracks[k].shape];
    if (shape.type == objectSign) continue;
    shown.push_back(static_cast<int>(k));
    boxes.push_back(groundBoxOf(set.tracks[k].entries[entries[k]], shape));
  }
  for (size_t i = 0; i < boxes.size(); i++)
    for (size_t j = i + 1; j < boxes.size(); j++)
      if (boxesTouch(boxes[i], boxes[j])) out.push_back({shown[i], shown[j]});
}

// ===== Riding along =====

// Camera pose for sitting in a box: seat (box frame, metres) -> world; yaw from the box's length axis
// (its z) in world x-z, as setPose counts it. pose.pitch is left as it was.
inline void ridePose(const Transform& boxToWorld, const float seat[3], Pose& pose) {
  applyTransform(seat[0], seat[1], seat[2], boxToWorld, pose.x, pose.y, pose.z);
  pose.yaw = atan2f(boxToWorld.R[0][2], boxToWorld.R[2][2]);
}

// One row per track at clock `time` (seconds), at objectEntriesAt's entry. A shape that changes form
// draws that entry's step only, unless the entry is fixed.
inline void objectsOnPicture(const ObjectSet& set, const std::vector<int>& fixed, double time,
                             const Transform& worldToCamera, std::vector<ObjectOnPicture>& out) {
  std::vector<int> entries;
  objectEntriesAt(set, fixed, time, entries);
  out.assign(set.tracks.size(), ObjectOnPicture{});
  for (size_t k = 0; k < set.tracks.size(); k++) {
    const ObjectTrack& track = set.tracks[k];
    out[k].onlyStep = -1;
    if (entries[k] < 0) continue;
    out[k].present = 1;
    composeTransforms(track.entries[entries[k]].boxToWorld, worldToCamera, out[k].boxToCamera);
    const bool isFixed = k < fixed.size() && fixed[k] >= 0;
    if (!isFixed && objectChangesForm(set.shapes[track.shape].type)) out[k].onlyStep = entries[k];
  }
}

#endif
