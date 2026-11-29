// CPU test: composeTransforms and invertTransform (production/generic/geometry.h).
// Run with ./tests/run.sh, or alone:
//   g++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off -Isrc tests/test_transforms.cpp -o build/test_transforms
//   ./build/test_transforms

#include <cmath>
#include <cstdio>
#include "../production/generic/geometry.h"   // Transform, applyTransform, composeTransforms, invertTransform

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

// The largest difference in R only (9 numbers).
float rotationGap(const Transform& a, const Transform& b) {
  float gap = 0.0f;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) gap = fmaxf(gap, fabsf(a.R[i][j] - b.R[i][j]));
  return gap;
}

// The largest difference in t only (metres).
float shiftGap(const Transform& a, const Transform& b) {
  return fmaxf(fabsf(a.t[0] - b.t[0]), fmaxf(fabsf(a.t[1] - b.t[1]), fabsf(a.t[2] - b.t[2])));
}

// The largest difference between two transforms, over all 12 numbers.
float largestGap(const Transform& a, const Transform& b) {
  float gap = 0.0f;
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) gap = fmaxf(gap, fabsf(a.R[i][j] - b.R[i][j]));
    gap = fmaxf(gap, fabsf(a.t[i] - b.t[i]));
  }
  return gap;
}

// Print a transform as R rows and t.
void show(const char* name, const Transform& T) {
  printf("      %s: R {{%g, %g, %g}, {%g, %g, %g}, {%g, %g, %g}}, t (%g, %g, %g)\n", name,
         T.R[0][0], T.R[0][1], T.R[0][2], T.R[1][0], T.R[1][1], T.R[1][2],
         T.R[2][0], T.R[2][1], T.R[2][2], T.t[0], T.t[1], T.t[2]);
}

// Filled with 7s before each call, so an output the function never writes shows.
Transform garbage() {
  Transform T;
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) T.R[i][j] = 7.0f;
    T.t[i] = 7.0f;
  }
  return T;
}

// A rotation that is not a simple quarter turn: 37 deg right (about y), then
// 5 deg down (about x), and a shift.
Transform awkward() {
  const float a = 37.0f * 3.14159265f / 180.0f, b = 5.0f * 3.14159265f / 180.0f;
  const float ca = cosf(a), sa = sinf(a), cb = cosf(b), sb = sinf(b);
  const float turn[3][3] = {{ca, 0, sa}, {0, 1, 0}, {-sa, 0, ca}};
  const float tilt[3][3] = {{1, 0, 0}, {0, cb, -sb}, {0, sb, cb}};
  Transform T;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      T.R[i][j] = tilt[i][0] * turn[0][j] + tilt[i][1] * turn[1][j] + tilt[i][2] * turn[2][j];
  T.t[0] = 12.5f; T.t[1] = -1.25f; T.t[2] = 40.0f;
  return T;
}

int main() {
  const Transform identity = {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {0, 0, 0}};
  const Transform quarterTurn = {{{0, 0, 1}, {0, 1, 0}, {-1, 0, 0}}, {10, 0, 5}};    // 90 deg right
  const Transform quarterTurnBack = {{{0, 0, -1}, {0, 1, 0}, {1, 0, 0}}, {5, 0, -10}};
  const Transform secondTurn = {{{0, 0, 1}, {0, 1, 0}, {-1, 0, 0}}, {0, -1.5f, 0}};
  const Transform halfTurn = {{{-1, 0, 0}, {0, 1, 0}, {0, 0, -1}}, {5, -1.5f, -10}};  // both in a row

  // ---- The worked examples, exact ----
  Transform out = garbage();
  invertTransform(quarterTurn, out);
  show("invert(quarter turn)", out);
  report("1. invert: R {{0,0,1},{0,1,0},{-1,0,0}}, t (10,0,5) -> R {{0,0,-1},{0,1,0},{1,0,0}}, t (5,0,-10)",
         largestGap(out, quarterTurnBack) == 0.0f);

  out = garbage();
  composeTransforms(quarterTurn, secondTurn, out);
  show("compose(quarter turn, second turn)", out);
  report("2. compose: two quarter turns, t (10,0,5) then t (0,-1.5,0) -> half turn, t (5,-1.5,-10)",
         largestGap(out, halfTurn) == 0.0f);

  // ---- A transform with its inverse is the identity, both orders ----
  const Transform T = awkward();
  Transform inverse = garbage();
  invertTransform(T, inverse);
  Transform there = garbage(), back = garbage();
  composeTransforms(T, inverse, there);
  composeTransforms(inverse, T, back);
  show("compose(T, invert(T))", there);
  char name[200];
  // R within 1e-6. t within 1e-5 m: T's shift reaches 40 m, where one float
  // step is 3.8e-6, so a shift that should cancel to 0 can be a step or two off.
  snprintf(name, sizeof name, "3. compose(T, invert(T)) is the identity: R within 1e-6 (off by %g), t within 1e-5 m (off by %g)",
           rotationGap(there, identity), shiftGap(there, identity));
  report(name, rotationGap(there, identity) < 1e-6f && shiftGap(there, identity) < 1e-5f);
  snprintf(name, sizeof name, "4. compose(invert(T), T) is the identity: R within 1e-6 (off by %g), t within 1e-5 m (off by %g)",
           rotationGap(back, identity), shiftGap(back, identity));
  report(name, rotationGap(back, identity) < 1e-6f && shiftGap(back, identity) < 1e-5f);

  // ---- compose agrees with applying the two one after the other ----
  const float x = 2.0f, y = 1.5f, z = 10.0f;
  float bx, by, bz, cx, cy, cz, ox, oy, oz;
  applyTransform(x, y, z, quarterTurn, bx, by, bz);
  applyTransform(bx, by, bz, T, cx, cy, cz);
  Transform both = garbage();
  composeTransforms(quarterTurn, T, both);
  applyTransform(x, y, z, both, ox, oy, oz);
  const float off = fmaxf(fabsf(ox - cx), fmaxf(fabsf(oy - cy), fabsf(oz - cz)));
  printf("      dot (2, 1.5, 10): one then the other (%g, %g, %g), composed (%g, %g, %g)\n",
         cx, cy, cz, ox, oy, oz);
  snprintf(name, sizeof name, "5. the composed transform moves a dot where the two in a row do, within 1e-5 m (off by %g)", off);
  report(name, off < 1e-5f);

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
