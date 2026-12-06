// CPU test: writeObjects and readObjects: a set written and read back is the same, and broken
// sets and broken files are refused. Writes into build/tests/.

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "../generic/objectfile.h"   // ObjectSet, writeObjects, readObjects, objectChangesForm

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

PathEntry entry(int frame, double time, float tx) {
  PathEntry e;
  e.frame = frame;
  e.time = time;
  const float R[3][3] = {{0, 0, 1}, {0, 1, 0}, {-1, 0, 0}};
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) e.boxToWorld.R[i][j] = R[i][j];
  e.boxToWorld.t[0] = tx;
  e.boxToWorld.t[1] = -1.5f;
  e.boxToWorld.t[2] = 20.25f;
  return e;
}

// A car with 3 dots seen at 2 frames, a pedestrian with no dots seen once, a sign with 1 dot and no track.
ObjectSet sample() {
  ObjectSet set;
  ObjectShape car;
  car.type = objectVehicle;
  car.halfSize[0] = 1.0f; car.halfSize[1] = 0.75f; car.halfSize[2] = 2.0f;
  car.name = "car-abc";
  car.dots = {{0.5f, -0.25f, 1.0f}, {-1.0f, 0.75f, -2.0f}, {0.0f, 0.0f, 0.125f}};
  car.colors = {{10, 20, 30}, {255, 0, 128}, {1, 2, 3}};
  car.steps = {0, 0, 1};
  ObjectShape person;
  person.type = objectPedestrian;
  person.halfSize[0] = 0.4f; person.halfSize[1] = 0.9f; person.halfSize[2] = 0.4f;
  person.name = "";
  ObjectShape sign;
  sign.type = objectSign;
  sign.halfSize[0] = 0.3f; sign.halfSize[1] = 0.3f; sign.halfSize[2] = 0.05f;
  sign.name = "sign";
  sign.dots = {{0.0f, 0.0f, 0.0f}};
  sign.colors = {{200, 200, 200}};
  sign.steps = {0};
  set.shapes = {car, person, sign};
  ObjectTrack carTrack;
  carTrack.shape = 0;
  carTrack.entries = {entry(4, 0.4, 100.0f), entry(7, 0.700001, 103.5f)};
  ObjectTrack personTrack;
  personTrack.shape = 1;
  personTrack.entries = {entry(0, 0.0, -3.0f)};
  set.tracks = {carTrack, personTrack};
  return set;
}

bool sameSet(const ObjectSet& a, const ObjectSet& b) {
  if (a.shapes.size() != b.shapes.size() || a.tracks.size() != b.tracks.size()) return false;
  for (size_t k = 0; k < a.shapes.size(); k++) {
    const ObjectShape& s = a.shapes[k];
    const ObjectShape& t = b.shapes[k];
    if (s.type != t.type || memcmp(s.halfSize, t.halfSize, sizeof s.halfSize) != 0 || s.name != t.name) return false;
    if (s.dots.size() != t.dots.size() || s.colors.size() != t.colors.size() || s.steps != t.steps) return false;
    if (!s.dots.empty() && (memcmp(s.dots.data(), t.dots.data(), s.dots.size() * sizeof(Point)) != 0 ||
                            memcmp(s.colors.data(), t.colors.data(), s.colors.size() * sizeof(Color)) != 0)) return false;
  }
  for (size_t k = 0; k < a.tracks.size(); k++) {
    const ObjectTrack& s = a.tracks[k];
    const ObjectTrack& t = b.tracks[k];
    if (s.shape != t.shape || s.entries.size() != t.entries.size()) return false;
    for (size_t i = 0; i < s.entries.size(); i++)
      if (s.entries[i].frame != t.entries[i].frame || s.entries[i].time != t.entries[i].time ||
          memcmp(&s.entries[i].boxToWorld, &t.entries[i].boxToWorld, sizeof(Transform)) != 0) return false;
  }
  return true;
}

std::vector<unsigned char> readBytes(const char* path) {
  std::vector<unsigned char> bytes;
  FILE* f = fopen(path, "rb");
  if (!f) return bytes;
  int c;
  while ((c = fgetc(f)) != EOF) bytes.push_back(static_cast<unsigned char>(c));
  fclose(f);
  return bytes;
}

void writeBytes(const char* path, const std::vector<unsigned char>& bytes, size_t count) {
  FILE* f = fopen(path, "wb");
  if (!f) return;
  fwrite(bytes.data(), 1, count, f);
  fclose(f);
}

int main() {
  const char* path = "build/tests/test_objectfile.bin";
  const char* broken = "build/tests/test_objectfile_broken.bin";
  const ObjectSet set = sample();

  // ---- a. write, read back ----
  report("a1. the sample set is written", writeObjects(path, set));
  ObjectSet back;
  report("a2. it is read", readObjects(path, back));
  report("a3. what was read is the same: 3 shapes, 2 tracks, every dot, colour, step and path entry", sameSet(set, back));
  const std::vector<unsigned char> bytes = readBytes(path);
  // 18 + shapes (24 + 7 + 3 * 19) + 24 + (24 + 4 + 19) + tracks (8 + 2 * 60) + (8 + 60).
  char name[200];
  snprintf(name, sizeof name, "a4. the file is 373 bytes (got %zu)", bytes.size());
  report(name, bytes.size() == 373);
  report("a5. an empty set is written and read back empty",
         writeObjects(broken, ObjectSet()) && readObjects(broken, back) && back.shapes.empty() && back.tracks.empty());

  // ---- b. sets that must not be written ----
  fflush(stdout);
  {
    ObjectSet bad = sample();
    bad.shapes[0].colors.pop_back();
    report("b1. a shape with 3 dots and 2 colours is refused", !writeObjects(broken, bad));
  }
  {
    ObjectSet bad = sample();
    bad.shapes[0].steps = {1, 0, 1};
    report("b2. steps not sorted are refused", !writeObjects(broken, bad));
  }
  {
    ObjectSet bad = sample();
    bad.tracks[1].shape = 3;
    report("b3. a track naming shape 3 of 3 is refused", !writeObjects(broken, bad));
  }
  {
    ObjectSet bad = sample();
    bad.tracks[0].entries[1].time = 0.4;
    report("b4. two path entries at the same time are refused", !writeObjects(broken, bad));
  }

  // ---- c. files that must not be read ----
  {
    ObjectSet out = sample();
    report("c1. a file that is not there: false, set left empty",
           !readObjects("build/tests/no_such_objects_file.bin", out) && out.shapes.empty() && out.tracks.empty());
  }
  {
    std::vector<unsigned char> wrong = bytes;
    wrong[9] = '2';   // PWOBJECTS2
    writeBytes(broken, wrong, wrong.size());
    report("c2. a wrong label is refused", !readObjects(broken, back));
  }
  {
    int refused = 0;
    for (size_t cut = 0; cut < bytes.size(); cut++) {
      writeBytes(broken, bytes, cut);
      fclose(stderr);   // 373 refusals: keep the output readable
      stderr = fopen("/dev/null", "w");
      refused += !readObjects(broken, back) && back.shapes.empty() && back.tracks.empty();
    }
    snprintf(name, sizeof name, "c3. cut short at every length 0 to 372: refused %d of 373 times", refused);
    report(name, refused == 373);
  }
  {
    std::vector<unsigned char> longer = bytes;
    longer.push_back(0);
    writeBytes(broken, longer, longer.size());
    report("c4. one extra byte at the end is refused", !readObjects(broken, back));
  }

  // ---- d. which types change form ----
  report("d1. pedestrians and cyclists change form; vehicles and signs do not",
         objectChangesForm(objectPedestrian) && objectChangesForm(objectCyclist) &&
         !objectChangesForm(objectVehicle) && !objectChangesForm(objectSign));

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
