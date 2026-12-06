// CPU test: mirrorVehicleDots: each vehicle keeps the box half (left or right of its centre line) with
// more dots and gets that half's mirror image; other types are left alone.

#include <cstdio>
#include <cstring>
#include <vector>
#include "../generic/object_mirror.h"   // mirrorVehicleDots, MirrorCounts

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

ObjectShape shape(int type, const std::vector<Point>& dots, const std::vector<int>& steps) {
  ObjectShape s;
  s.type = type;
  s.halfSize[0] = 1.0f; s.halfSize[1] = 0.75f; s.halfSize[2] = 2.0f;
  s.dots = dots;
  s.steps = steps;
  for (size_t i = 0; i < dots.size(); i++) s.colors.push_back(Color{(unsigned char)(10 * (i + 1)), 0, (unsigned char)i});
  return s;
}

// How many of the shape's dots are exactly (x, y, z) with this colour's red and this step.
int count(const ObjectShape& s, float x, float y, float z, int red, int step) {
  int n = 0;
  for (size_t i = 0; i < s.dots.size(); i++)
    n += s.dots[i].x == x && s.dots[i].y == y && s.dots[i].z == z && s.colors[i].r == red && s.steps[i] == step;
  return n;
}

int main() {
  // Car 0: three dots on the right (x > 0), one on the left, one on the centre line.
  // Car 1: one on the right, two on the left. Car 2: one each side (a tie). Then a pedestrian and a sign.
  ObjectSet set;
  set.shapes = {
      shape(objectVehicle, {{0.9f, 0.1f, 1.0f}, {-0.8f, 0.2f, 1.5f}, {0.5f, -0.3f, -1.0f}, {0.0f, -0.7f, 0.0f}, {0.7f, 0.0f, 0.5f}},
            {0, 0, 1, 1, 2}),
      shape(objectVehicle, {{0.4f, 0.0f, 0.0f}, {-0.6f, 0.1f, 1.0f}, {-0.9f, 0.2f, -1.0f}}, {0, 3, 3}),
      shape(objectVehicle, {{0.3f, 0.0f, 0.0f}, {-0.3f, 0.5f, 1.0f}}, {0, 1}),
      shape(objectPedestrian, {{0.2f, 0.0f, 0.0f}, {0.3f, 0.1f, 0.0f}, {-0.1f, 0.0f, 0.0f}}, {0, 0, 1}),
      shape(objectSign, {{0.2f, 0.0f, 0.0f}, {0.25f, 0.1f, 0.0f}, {-0.1f, 0.0f, 0.0f}}, {0, 0, 0}),
      shape(objectVehicle, {}, {})};
  const ObjectSet before = set;
  const MirrorCounts counts = mirrorVehicleDots(set);

  // ---- a. car 0: the right half is kept and mirrored ----
  const ObjectShape& a = set.shapes[0];
  report("a1. car 0 has 7 dots: 3 right, their 3 mirror images, 1 on the centre line", a.dots.size() == 7);
  report("a2. each right dot is still there once, colour and step unchanged",
         count(a, 0.9f, 0.1f, 1.0f, 10, 0) == 1 && count(a, 0.5f, -0.3f, -1.0f, 30, 1) == 1 && count(a, 0.7f, 0.0f, 0.5f, 50, 2) == 1);
  report("a3. each has a mirror image at -x with the same y, z, colour and step",
         count(a, -0.9f, 0.1f, 1.0f, 10, 0) == 1 && count(a, -0.5f, -0.3f, -1.0f, 30, 1) == 1 && count(a, -0.7f, 0.0f, 0.5f, 50, 2) == 1);
  report("a4. the left dot it had is gone", count(a, -0.8f, 0.2f, 1.5f, 20, 0) == 0);
  report("a5. the dot on the centre line is there once", count(a, 0.0f, -0.7f, 0.0f, 40, 1) == 1);

  // ---- b. car 1: the left half is kept and mirrored ----
  const ObjectShape& b = set.shapes[1];
  report("b1. car 1 has 4 dots: 2 left and their 2 mirror images",
         b.dots.size() == 4 && count(b, -0.6f, 0.1f, 1.0f, 20, 3) == 1 && count(b, 0.6f, 0.1f, 1.0f, 20, 3) == 1 &&
         count(b, -0.9f, 0.2f, -1.0f, 30, 3) == 1 && count(b, 0.9f, 0.2f, -1.0f, 30, 3) == 1);
  report("b2. the right dot it had is gone", count(b, 0.4f, 0.0f, 0.0f, 10, 0) == 0);

  // ---- c. a tie keeps the right half ----
  const ObjectShape& c = set.shapes[2];
  report("c1. car 2, one dot each side: the right one and its mirror image",
         c.dots.size() == 2 && count(c, 0.3f, 0.0f, 0.0f, 10, 0) == 1 && count(c, -0.3f, 0.0f, 0.0f, 10, 0) == 1);

  // ---- d. what must not change ----
  for (int k = 3; k <= 4; k++) {
    const ObjectShape& s = set.shapes[k];
    const ObjectShape& t = before.shapes[k];
    report(k == 3 ? "d1. the pedestrian is unchanged" : "d2. the sign is unchanged",
           s.dots.size() == t.dots.size() && s.steps == t.steps &&
           memcmp(s.dots.data(), t.dots.data(), s.dots.size() * sizeof(Point)) == 0 &&
           memcmp(s.colors.data(), t.colors.data(), s.colors.size() * sizeof(Color)) == 0);
  }
  report("d3. a vehicle with no dots still has none", set.shapes[5].dots.empty());
  report("d4. half sizes and types are unchanged",
         set.shapes[0].type == objectVehicle && memcmp(set.shapes[0].halfSize, before.shapes[0].halfSize, sizeof before.shapes[0].halfSize) == 0);

  // ---- e. the set is still one the objects file takes; the counts add up ----
  bool sorted = true, lengths = true;
  for (const ObjectShape& s : set.shapes) {
    lengths = lengths && s.colors.size() == s.dots.size() && s.steps.size() == s.dots.size();
    for (size_t i = 1; i < s.steps.size(); i++) sorted = sorted && s.steps[i] >= s.steps[i - 1];
  }
  report("e1. every shape's dots, colours and steps are the same length", lengths);
  report("e2. every shape's steps are still sorted", sorted);
  report("e3. objectSetProblem finds nothing wrong", objectSetProblem(set) == nullptr);
  char name[160];
  snprintf(name, sizeof name, "e4. counts: 3 vehicles changed, 3 dots removed, 6 added (got %d, %lld, %lld)",
           counts.vehicles, counts.removed, counts.added);
  report(name, counts.vehicles == 3 && counts.removed == 3 && counts.added == 6);

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
