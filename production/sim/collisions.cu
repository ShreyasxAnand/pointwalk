// Every recorded frame of an objects file: which pairs of boxes touch (touchingPairs). In a recording
// nothing crashed, so each touching pair is box noise or objects really close. Usage: collisions <objects file>

#include <algorithm>   // sort, max
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include "../generic/objectfile.h"   // ObjectSet, readObjects
#include "../generic/worldstate.h"   // fixedEntries, objectEntriesAt, touchingPairs

// How far two touching boxes overlap from above, metres: the smallest shadow overlap over the 4 edge directions.
static float overlapDepth(const GroundBox& a, const GroundBox& b) {
  const float axes[4][2] = {{a.dirX, a.dirZ}, {a.dirZ, -a.dirX}, {b.dirX, b.dirZ}, {b.dirZ, -b.dirX}};
  float depth = 1e30f;
  for (int k = 0; k < 4; k++) {
    const float gap = fabsf((b.x - a.x) * axes[k][0] + (b.z - a.z) * axes[k][1]);
    depth = std::min(depth, groundBoxShadowRadius(a, axes[k][0], axes[k][1]) + groundBoxShadowRadius(b, axes[k][0], axes[k][1]) - gap);
  }
  return depth;
}

int main(int argc, char** argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s <objects file>\n", argv[0]);
    return 1;
  }
  ObjectSet set;
  if (!readObjects(argv[1], set)) return 1;
  const std::vector<int> fixed = fixedEntries(set);

  // Every recorded time, once (the frames).
  std::map<int, double> timeOfFrame;
  for (const ObjectTrack& t : set.tracks)
    for (const PathEntry& e : t.entries) timeOfFrame[e.frame] = e.time;

  const char* typeNames[6] = {"unknown", "vehicle", "pedestrian", "sign", "cyclist", "ego"};
  auto typeOf = [&](int k) {
    const int t = set.shapes[set.tracks[k].shape].type;
    return t >= 0 && t <= 5 ? t : 0;
  };

  std::vector<int> entries;
  std::vector<std::pair<int, int>> pairs;
  std::map<std::pair<int, int>, int> framesOfPair;   // pair -> frames it touches in
  std::map<std::pair<int, int>, int> pairsOfTypes;   // (type, type) -> distinct pairs
  std::map<std::pair<int, int>, float> deepestOfPair; // pair -> largest overlap depth, metres
  long long touchingAtFrames = 0;
  int framesWithAny = 0, mostAtOnce = 0, mostFrame = -1;
  for (const auto& ft : timeOfFrame) {
    objectEntriesAt(set, fixed, ft.second, entries);
    touchingPairs(set, entries, pairs);
    touchingAtFrames += static_cast<long long>(pairs.size());
    framesWithAny += !pairs.empty();
    if (static_cast<int>(pairs.size()) > mostAtOnce) { mostAtOnce = static_cast<int>(pairs.size()); mostFrame = ft.first; }
    for (const auto& p : pairs) {
      framesOfPair[p]++;
      const GroundBox a = groundBoxOf(set.tracks[p.first].entries[entries[p.first]], set.shapes[set.tracks[p.first].shape]);
      const GroundBox b = groundBoxOf(set.tracks[p.second].entries[entries[p.second]], set.shapes[set.tracks[p.second].shape]);
      deepestOfPair[p] = std::max(deepestOfPair[p], overlapDepth(a, b));
    }
  }
  int under5cm = 0, under20cm = 0;
  for (const auto& pd : deepestOfPair) { under5cm += pd.second < 0.05f; under20cm += pd.second < 0.20f; }
  for (const auto& pf : framesOfPair) {
    int a = typeOf(pf.first.first), b = typeOf(pf.first.second);
    if (a > b) std::swap(a, b);
    pairsOfTypes[{a, b}]++;
  }

  printf("%zu tracks, %zu frames\n", set.tracks.size(), timeOfFrame.size());
  printf("touching pairs: %zu distinct, %lld pair-frames; frames with any: %d; most at once: %d (frame %d)\n",
         framesOfPair.size(), touchingAtFrames, framesWithAny, mostAtOnce, mostFrame);
  printf("deepest overlap per pair: %d of %zu under 5 cm, %d under 20 cm\n", under5cm, framesOfPair.size(), under20cm);
  for (const auto& pt : pairsOfTypes)
    printf("  %-10s - %-10s %d pairs\n", typeNames[pt.first.first], typeNames[pt.first.second], pt.second);
  std::vector<std::pair<int, std::pair<int, int>>> longest;
  for (const auto& pf : framesOfPair) longest.push_back({pf.second, pf.first});
  std::sort(longest.rbegin(), longest.rend());
  auto sizeOf = [&](int k) {
    static char text[64];
    const float* h = set.shapes[set.tracks[k].shape].halfSize;
    snprintf(text, sizeof(text), "%.1f x %.1f m", 2 * h[2], 2 * h[0]);
    return std::string(text);
  };
  for (size_t i = 0; i < longest.size() && i < 8; i++) {
    const int a = longest[i].second.first, b = longest[i].second.second;
    printf("  %3d frames, deepest %3.0f cm: track %d (%s%s, %s) - track %d (%s%s, %s)\n", longest[i].first,
           100.0f * deepestOfPair[longest[i].second],
           a, typeNames[typeOf(a)], fixed[a] >= 0 ? ", parked" : "", sizeOf(a).c_str(),
           b, typeNames[typeOf(b)], fixed[b] >= 0 ? ", parked" : "", sizeOf(b).c_str());
  }
  return 0;
}
