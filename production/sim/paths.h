#ifndef POINTWALK_SIM_PATHS_H
#define POINTWALK_SIM_PATHS_H

// The sim's view of a recorded path: positions as metres along it.

#include <cmath>
#include <vector>
#include "../generic/objectfile.h"   // PathEntry

// ===== Distance along a path =====

// Per entry: metres travelled since the first entry, on the ground (world x-z, y ignored),
// as straight lines between neighbouring box centres. Never decreases.
inline void pathDistances(const PathEntry* entries, int numEntries, std::vector<float>& out) {
  out.clear();
  if (numEntries <= 0) return;
  out.push_back(0.0f);
  for (int i = 1; i < numEntries; i++) {
    const float dx = entries[i].boxToWorld.t[0] - entries[i - 1].boxToWorld.t[0];
    const float dz = entries[i].boxToWorld.t[2] - entries[i - 1].boxToWorld.t[2];
    out.push_back(out[i - 1] + sqrtf(dx * dx + dz * dz));
  }
}

// ===== Pose at a distance =====

// Box -> world at s metres along the path (distances: pathDistances). False past the end or with no entries;
// s <= 0 gives the first entry. Centre: straight between the two neighbours; rotation: the nearer one's.
inline bool poseAtDistance(const PathEntry* entries, const float* distances, int numEntries, float s, Transform& boxToWorld) {
  if (numEntries <= 0) return false;
  if (s > distances[numEntries - 1]) return false;
  if (s <= 0.0f) {
    boxToWorld = entries[0].boxToWorld;
    return true;
  }
  int next = 1;   // the first entry at or past s, so the one before it is short of s
  while (distances[next] < s) next++;
  const Transform& a = entries[next - 1].boxToWorld;
  const Transform& b = entries[next].boxToWorld;
  const float fraction = (s - distances[next - 1]) / (distances[next] - distances[next - 1]);
  boxToWorld = fraction > 0.5f ? b : a;
  for (int i = 0; i < 3; i++) boxToWorld.t[i] = a.t[i] + fraction * (b.t[i] - a.t[i]);
  return true;
}

// ===== Editing a path =====

// Moves entry `handle` by (dx, dz) metres on the ground and its neighbours less: none `reach` entries away or more.
// reach <= 0: every entry moves by the whole (dx, dz). Heights, rotations and times are not changed.
inline void bendPath(PathEntry* entries, int numEntries, int handle, float dx, float dz, int reach) {
  const float pi = 3.14159265f;
  for (int i = 0; i < numEntries; i++) {
    const int away = i > handle ? i - handle : handle - i;
    float weight = 1.0f;
    if (reach > 0) weight = away >= reach ? 0.0f : 0.5f * (1.0f + cosf(pi * away / reach));
    entries[i].boxToWorld.t[0] += weight * dx;
    entries[i].boxToWorld.t[2] += weight * dz;
  }
}

// Turns entries first..last (cut to the path) about the vertical to face from the entry before to the entry after.
// Where those two are under 1 cm apart on the ground (standing still), the rotation is kept.
inline void aimPath(PathEntry* entries, int numEntries, int first, int last) {
  if (first < 0) first = 0;
  if (last > numEntries - 1) last = numEntries - 1;
  for (int i = first; i <= last; i++) {
    const float* before = entries[i > 0 ? i - 1 : i].boxToWorld.t;
    const float* after = entries[i < numEntries - 1 ? i + 1 : i].boxToWorld.t;
    const float dx = after[0] - before[0], dz = after[2] - before[2];
    if (dx * dx + dz * dz < 0.01f * 0.01f) continue;
    const float yaw = atan2f(dx, dz);
    const float c = cosf(yaw), s = sinf(yaw);
    float (*R)[3] = entries[i].boxToWorld.R;
    R[0][0] = c;    R[0][1] = 0.0f; R[0][2] = s;
    R[1][0] = 0.0f; R[1][1] = 1.0f; R[1][2] = 0.0f;
    R[2][0] = -s;   R[2][1] = 0.0f; R[2][2] = c;
  }
}

#endif
