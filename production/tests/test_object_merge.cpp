// CPU test: mergeTracks (generic/object_merge.h): two tracks that move together become one object with one
// box around both, both sets of dots, and one path.

#include <cmath>
#include <cstdio>
#include <vector>
#include "../generic/object_merge.h"   // mergeTracks

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

bool near(float a, float b) { return fabsf(a - b) < 1e-4f; }

// A path entry at frame `frame`, box centre (x, y, z), length axis turned `yaw` from world z towards x.
PathEntry at(int frame, float x, float y, float z, float yaw) {
  PathEntry e = PathEntry();
  e.frame = frame;
  e.time = 0.1 * frame;
  e.boxToWorld.R[0][0] = cosf(yaw);
  e.boxToWorld.R[0][2] = sinf(yaw);
  e.boxToWorld.R[1][1] = 1.0f;
  e.boxToWorld.R[2][0] = -sinf(yaw);
  e.boxToWorld.R[2][2] = cosf(yaw);
  e.boxToWorld.t[0] = x;
  e.boxToWorld.t[1] = y;
  e.boxToWorld.t[2] = z;
  return e;
}

ObjectShape shape(int type, float halfWidth, float halfHeight, float halfLength, const std::vector<Point>& dots, const std::vector<int>& steps) {
  ObjectShape s;
  s.type = type;
  s.halfSize[0] = halfWidth; s.halfSize[1] = halfHeight; s.halfSize[2] = halfLength;
  s.name = "shape";
  s.dots = dots;
  s.steps = steps;
  for (size_t i = 0; i < dots.size(); i++) s.colors.push_back(Color{(unsigned char)(10 * (i + 1)), 0, (unsigned char)type});
  return s;
}

// Where the shape has a dot at (x, y, z): its index, or -1.
int dotAt(const ObjectShape& s, float x, float y, float z) {
  for (size_t i = 0; i < s.dots.size(); i++)
    if (near(s.dots[i].x, x) && near(s.dots[i].y, y) && near(s.dots[i].z, z)) return static_cast<int>(i);
  return -1;
}

// Three tracks: a pedestrian, a truck (2 x 2 x 4 m) driving along world x, and a trailer (2 x 1 x 2 m) whose
// centre is always 4 m behind the truck's and 0.5 m lower (y is down), seen from frame 11 on.
ObjectSet scene() {
  ObjectSet set;
  set.shapes.push_back(shape(objectPedestrian, 0.3f, 0.9f, 0.3f, {{0, 0, 0}}, {0}));
  set.shapes.push_back(shape(objectVehicle, 1.0f, 1.0f, 2.0f, {{0, 0, 0}, {0.5f, -1.0f, 2.0f}}, {0, 2}));
  set.shapes.push_back(shape(objectVehicle, 1.0f, 0.5f, 1.0f, {{0, 0, 0}, {-1.0f, 0.5f, -1.0f}}, {0, 1}));
  const float halfPi = 1.5707964f;
  set.tracks.resize(3);
  set.tracks[0].shape = 0;
  set.tracks[0].entries = {at(10, 50, 0, 50, 0)};
  set.tracks[1].shape = 1;
  set.tracks[2].shape = 2;
  for (int f = 10; f <= 13; f++) set.tracks[1].entries.push_back(at(f, 10.0f + f, 0, 5, halfPi));
  for (int f = 11; f <= 13; f++) set.tracks[2].entries.push_back(at(f, 10.0f + f - 4.0f, 0.5f, 5, halfPi));
  return set;
}

int main() {
  ObjectSet set = scene();
  MergeReport r;
  report("a1. mergeTracks returns true", mergeTracks(set, 1, 2, r));
  report("a2. one track and one shape fewer", set.tracks.size() == 2 && set.shapes.size() == 2);
  report("a3. the other track is untouched", set.tracks[0].entries.size() == 1 && set.shapes[set.tracks[0].shape].type == objectPedestrian &&
                                             set.shapes[set.tracks[0].shape].dots.size() == 1);
  report("a4. frames seen together: 3", r.framesTogether == 3);
  report("a5. the two moved as one: spread 0", r.spread < 1e-4f);

  const ObjectTrack& track = set.tracks[1];
  const ObjectShape& s = set.shapes[track.shape];
  // Along the length: the truck covers -2..2, the trailer -5..-3: -5..2. Height (y down): truck -1..1, trailer 0..1.
  report("b1. the box covers both: 2 m wide, 2 m high, 7 m long", near(s.halfSize[0], 1.0f) && near(s.halfSize[1], 1.0f) && near(s.halfSize[2], 3.5f));
  report("b2. it is still a vehicle", s.type == objectVehicle);
  report("b3. the path keeps the first track's 4 entries, frames and times", track.entries.size() == 4 && track.entries[0].frame == 10 &&
                                                                              track.entries[3].frame == 13 && track.entries[3].time == 0.1 * 13);
  // The new centre is 1.5 m behind the truck's centre; the truck drives along +x.
  report("b4. the box centre moved 1.5 m back along the path", near(track.entries[0].boxToWorld.t[0], 18.5f) && near(track.entries[3].boxToWorld.t[0], 21.5f) &&
                                                               near(track.entries[0].boxToWorld.t[1], 0.0f) && near(track.entries[0].boxToWorld.t[2], 5.0f));
  report("b5. the rotation is the first track's", near(track.entries[2].boxToWorld.R[0][2], 1.0f) && near(track.entries[2].boxToWorld.R[2][0], -1.0f));

  report("c1. all 4 dots are there, with colours and steps", s.dots.size() == 4 && s.colors.size() == 4 && s.steps.size() == 4);
  report("c2. the truck's dots moved 1.5 m forward in the new box", dotAt(s, 0, 0, 1.5f) >= 0 && dotAt(s, 0.5f, -1.0f, 3.5f) >= 0);
  // Trailer dot (0,0,0) is 4 m behind and 0.5 m below the truck's centre: (0, 0.5, -4), then + 1.5 along z.
  report("c3. the trailer's dots are placed in the new box", dotAt(s, 0, 0.5f, -2.5f) >= 0 && dotAt(s, -1.0f, 1.0f, -3.5f) >= 0);
  const int trailerDot = dotAt(s, 0, 0.5f, -2.5f), trailerDot2 = dotAt(s, -1.0f, 1.0f, -3.5f), truckDot2 = dotAt(s, 0.5f, -1.0f, 3.5f);
  report("c4. a trailer dot keeps its colour", trailerDot >= 0 && s.colors[trailerDot].r == 10 && s.colors[trailerDot].b == objectVehicle);
  // The trailer's entry 0 is frame 11 = the truck's entry 1; its entry 1 is frame 12 = the truck's entry 2.
  report("c5. a trailer dot's step is the first track's entry of the same frame", trailerDot >= 0 && trailerDot2 >= 0 &&
                                                                                  s.steps[trailerDot] == 1 && s.steps[trailerDot2] == 2);
  report("c6. a truck dot keeps its step", truckDot2 >= 0 && s.steps[truckDot2] == 2);
  bool sorted = true;
  for (size_t i = 1; i < s.steps.size(); i++) sorted = sorted && s.steps[i] >= s.steps[i - 1];
  report("c7. the dots are sorted by step, and the set can be written", sorted && objectSetProblem(set) == nullptr);

  ObjectSet other = scene();
  report("d1. the same track twice: false", !mergeTracks(other, 1, 1, r));
  report("d2. a track that does not exist: false", !mergeTracks(other, 1, 7, r) && !mergeTracks(other, -1, 2, r));
  ObjectSet apart = scene();
  apart.tracks[0].entries = {at(40, 50, 0, 50, 0)};
  report("d3. no frame in common: false, nothing changed", !mergeTracks(apart, 1, 0, r) && apart.tracks.size() == 3 && apart.shapes.size() == 3);

  ObjectSet reversed = scene();
  report("e1. the later track first (trailer, truck): true, the trailer's 3 entries are the path", mergeTracks(reversed, 2, 1, r) &&
                                                                                                   reversed.tracks.size() == 2 && reversed.tracks[1].entries.size() == 3);
  report("e2. the same 7 m box", near(reversed.shapes[reversed.tracks[1].shape].halfSize[2], 3.5f));

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
