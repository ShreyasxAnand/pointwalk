#ifndef POINTWALK_GENERIC_OBJECTFILE_H
#define POINTWALK_GENERIC_OBJECTFILE_H

// Objects file, little-endian: "PWOBJECTS1" (no '\0'), int numShapes, int numTracks, the shapes, the tracks.
// Layout of a shape and a track: writeObjects. Both functions print path and reason on failure.

#include <cstdio>
#include <cstring>   // memcmp
#include <string>
#include <vector>
#include "color.h"      // Color
#include "geometry.h"   // Transform, objectVehicle ..
#include "point.h"      // Point

// What an object is: never changes. Dots are in the box frame, sorted by step.
struct ObjectShape {
  int type;                  // objectVehicle, objectPedestrian, objectSign, objectCyclist; 0 unknown
  float halfSize[3];         // half width (x), half height (y), half length (z), metres
  std::string name;          // where it came from (the source's id); free text
  std::vector<Point> dots;
  std::vector<Color> colors;
  std::vector<int> steps;    // per dot: which entry of its recorded path it was measured at, from 0
};

// Where a shape was at one moment of the recording.
struct PathEntry {
  int frame;             // the recording's frame number
  double time;           // seconds since the recording's first frame
  Transform boxToWorld;  // box frame -> world frame
};

// One recorded path of one shape, entries in time order.
struct ObjectTrack {
  int shape;                       // index into ObjectSet.shapes
  std::vector<PathEntry> entries;
};

struct ObjectSet {
  std::vector<ObjectShape> shapes;
  std::vector<ObjectTrack> tracks;
};

// True if a shape of this type changes form between steps, so only one step's dots are drawn at a time.
inline bool objectChangesForm(int type) { return type == objectPedestrian || type == objectCyclist; }

const char objectFileLabel[] = "PWOBJECTS1";
const size_t objectFileLabelBytes = sizeof(objectFileLabel) - 1;   // 10, without the '\0'
const int objectFileLongestName = 4096;
static_assert(sizeof(Transform) == 12 * sizeof(float), "Transform must be 12 floats with no padding");

// Why the set cannot be written, or nullptr. Checks list lengths, step order and track -> shape numbers.
inline const char* objectSetProblem(const ObjectSet& set) {
  for (const ObjectShape& s : set.shapes) {
    if (s.colors.size() != s.dots.size() || s.steps.size() != s.dots.size())
      return "a shape's dots, colours and steps are not the same length";
    if (s.name.size() > static_cast<size_t>(objectFileLongestName)) return "a shape's name is too long";
    if (s.dots.size() > static_cast<size_t>(0x7fffffff)) return "a shape has more dots than an int can count";
    for (size_t i = 0; i < s.steps.size(); i++)
      if (s.steps[i] < 0 || (i > 0 && s.steps[i] < s.steps[i - 1])) return "a shape's steps are negative or not sorted";
  }
  for (const ObjectTrack& t : set.tracks) {
    if (t.shape < 0 || static_cast<size_t>(t.shape) >= set.shapes.size()) return "a track names a shape that does not exist";
    for (size_t i = 1; i < t.entries.size(); i++)
      if (!(t.entries[i].time > t.entries[i - 1].time)) return "a track's entries are not in time order";
  }
  return nullptr;
}

// Write the set. Shape: int type, 3 float halfSize, int nameBytes, name, int numDots, the Points, the
// Colors, the int steps. Track: int shape, int numEntries, then per entry int frame, double time, 12 floats.
inline bool writeObjects(const char* path, const ObjectSet& set) {
  if (const char* problem = objectSetProblem(set)) {
    fprintf(stderr, "%s: not written: %s\n", path, problem);
    return false;
  }
  FILE* f = fopen(path, "wb");
  if (!f) {
    fprintf(stderr, "%s: cannot open for writing\n", path);
    return false;
  }
  const int numShapes = static_cast<int>(set.shapes.size());
  const int numTracks = static_cast<int>(set.tracks.size());
  bool ok = fwrite(objectFileLabel, 1, objectFileLabelBytes, f) == objectFileLabelBytes
         && fwrite(&numShapes, sizeof(int), 1, f) == 1 && fwrite(&numTracks, sizeof(int), 1, f) == 1;
  for (size_t k = 0; ok && k < set.shapes.size(); k++) {
    const ObjectShape& s = set.shapes[k];
    const int nameBytes = static_cast<int>(s.name.size());
    const int numDots = static_cast<int>(s.dots.size());
    const size_t n = s.dots.size();
    ok = fwrite(&s.type, sizeof(int), 1, f) == 1 && fwrite(s.halfSize, sizeof(float), 3, f) == 3
      && fwrite(&nameBytes, sizeof(int), 1, f) == 1 && fwrite(s.name.data(), 1, s.name.size(), f) == s.name.size()
      && fwrite(&numDots, sizeof(int), 1, f) == 1
      && fwrite(s.dots.data(), sizeof(Point), n, f) == n && fwrite(s.colors.data(), sizeof(Color), n, f) == n
      && fwrite(s.steps.data(), sizeof(int), n, f) == n;
  }
  for (size_t k = 0; ok && k < set.tracks.size(); k++) {
    const ObjectTrack& t = set.tracks[k];
    const int numEntries = static_cast<int>(t.entries.size());
    ok = fwrite(&t.shape, sizeof(int), 1, f) == 1 && fwrite(&numEntries, sizeof(int), 1, f) == 1;
    for (size_t i = 0; ok && i < t.entries.size(); i++) {
      const PathEntry& e = t.entries[i];
      ok = fwrite(&e.frame, sizeof(int), 1, f) == 1 && fwrite(&e.time, sizeof(double), 1, f) == 1
        && fwrite(&e.boxToWorld, sizeof(Transform), 1, f) == 1;
    }
  }
  if (fclose(f) != 0) ok = false;
  if (!ok) fprintf(stderr, "%s: write failed\n", path);
  return ok;
}

// Read path; every count is checked against the bytes left in the file. On failure set is left empty.
inline bool readObjects(const char* path, ObjectSet& set) {
  set.shapes.clear();
  set.tracks.clear();
  FILE* f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "%s: cannot open for reading\n", path);
    return false;
  }
  long long fileBytes = -1;
  if (fseek(f, 0, SEEK_END) == 0) fileBytes = static_cast<long long>(ftell(f));
  if (fileBytes < 0 || fseek(f, 0, SEEK_SET) != 0) {
    fprintf(stderr, "%s: cannot find the file's size\n", path);
    fclose(f);
    return false;
  }
  char label[objectFileLabelBytes];
  int numShapes = 0, numTracks = 0;
  if (fread(label, 1, objectFileLabelBytes, f) != objectFileLabelBytes ||
      memcmp(label, objectFileLabel, objectFileLabelBytes) != 0 ||
      fread(&numShapes, sizeof(int), 1, f) != 1 || fread(&numTracks, sizeof(int), 1, f) != 1) {
    fprintf(stderr, "%s: not an objects file (no \"%s\" at the start)\n", path, objectFileLabel);
    fclose(f);
    return false;
  }
  const long long bytesPerDot = sizeof(Point) + sizeof(Color) + sizeof(int);
  const long long bytesPerEntry = sizeof(int) + sizeof(double) + sizeof(Transform);
  const char* why = nullptr;
  ObjectSet out;
  // Each shape is at least 24 bytes and each track at least 8: a count the file cannot hold is refused.
  if (numShapes < 0 || numTracks < 0 || numShapes * 24LL + numTracks * 8LL > fileBytes) why = "impossible shape or track count";
  for (int k = 0; !why && k < numShapes; k++) {
    ObjectShape s;
    int nameBytes = 0, numDots = 0;
    if (fread(&s.type, sizeof(int), 1, f) != 1 || fread(s.halfSize, sizeof(float), 3, f) != 3 ||
        fread(&nameBytes, sizeof(int), 1, f) != 1) { why = "ends inside a shape"; break; }
    if (nameBytes < 0 || nameBytes > objectFileLongestName) { why = "impossible name length"; break; }
    s.name.resize(nameBytes);
    if (fread(&s.name[0], 1, nameBytes, f) != static_cast<size_t>(nameBytes) ||
        fread(&numDots, sizeof(int), 1, f) != 1) { why = "ends inside a shape"; break; }
    if (numDots < 0 || numDots * bytesPerDot > fileBytes - static_cast<long long>(ftell(f))) { why = "impossible dot count"; break; }
    const size_t n = static_cast<size_t>(numDots);
    s.dots.resize(n);
    s.colors.resize(n);
    s.steps.resize(n);
    if (fread(s.dots.data(), sizeof(Point), n, f) != n || fread(s.colors.data(), sizeof(Color), n, f) != n ||
        fread(s.steps.data(), sizeof(int), n, f) != n) { why = "ends inside a shape's dots"; break; }
    out.shapes.push_back(std::move(s));
  }
  for (int k = 0; !why && k < numTracks; k++) {
    ObjectTrack t;
    int numEntries = 0;
    if (fread(&t.shape, sizeof(int), 1, f) != 1 || fread(&numEntries, sizeof(int), 1, f) != 1) { why = "ends inside a track"; break; }
    if (numEntries < 0 || numEntries * bytesPerEntry > fileBytes - static_cast<long long>(ftell(f))) { why = "impossible entry count"; break; }
    t.entries.resize(static_cast<size_t>(numEntries));
    for (PathEntry& e : t.entries)
      if (fread(&e.frame, sizeof(int), 1, f) != 1 || fread(&e.time, sizeof(double), 1, f) != 1 ||
          fread(&e.boxToWorld, sizeof(Transform), 1, f) != 1) { why = "ends inside a track's entries"; break; }
    if (why) break;
    out.tracks.push_back(std::move(t));
  }
  if (!why && static_cast<long long>(ftell(f)) != fileBytes) why = "has bytes after the last track";
  fclose(f);
  if (!why) why = objectSetProblem(out);
  if (why) {
    fprintf(stderr, "%s: %s\n", path, why);
    return false;
  }
  set.shapes.swap(out.shapes);
  set.tracks.swap(out.tracks);
  return true;
}

#endif
