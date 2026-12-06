// CPU test: boxesTouch: two boxes seen from above (turned about the vertical only) with height ranges
// overlap or not; touching edges count. Also groundBoxOf (a path entry -> a GroundBox).

#include <cmath>
#include <cstdio>
#include "../generic/worldstate.h"   // boxesTouch, groundBoxOf

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

// A car-sized box: 2 m wide, 4 m long, from y -1.5 (top) to 0 (ground); length axis at angle a
// from +z towards +x (radians).
GroundBox box(float x, float z, float a, float halfWidth = 1.0f, float halfLength = 2.0f) {
  GroundBox b;
  b.x = x;
  b.z = z;
  b.dirX = sinf(a);
  b.dirZ = cosf(a);
  b.halfWidth = halfWidth;
  b.halfLength = halfLength;
  b.yTop = -1.5f;
  b.yBottom = 0.0f;
  return b;
}

// Checks a against b and b against a: the answer must not depend on the order.
bool touch(const GroundBox& a, const GroundBox& b) {
  const bool ab = boxesTouch(a, b), ba = boxesTouch(b, a);
  if (ab != ba) printf("      (order matters: a,b %d but b,a %d)\n", ab, ba);
  return ab && ba;
}
bool apart(const GroundBox& a, const GroundBox& b) { return !boxesTouch(a, b) && !boxesTouch(b, a); }

int main() {
  const float q = 0.78539816f;   // 45 degrees

  report("a1. the same box touches itself", touch(box(0, 0, 0), box(0, 0, 0)));
  report("a2. 10 m apart along x: no touch", apart(box(0, 0, 0), box(10, 0, 0)));
  report("a3. side by side, 2 m between centres (edges meet exactly): touch", touch(box(0, 0, 0), box(2, 0, 0)));
  report("a4. side by side, 2.01 m between centres: no touch", apart(box(0, 0, 0), box(2.01f, 0, 0)));
  report("a5. nose to tail, 4 m between centres: touch", touch(box(0, 0, 0), box(0, 4, 0)));
  report("a6. nose to tail, 4.01 m: no touch", apart(box(0, 0, 0), box(0, 4.01f, 0)));

  // Both turned 45 deg and moved along the shared width axis: their x and z ranges overlap, the boxes do not.
  // Width axis of a 45 deg box: (cos 45, -sin 45). Edges meet at 2 m along it; 2.2 m leaves a 0.2 m gap.
  const float w = 2.2f * 0.70710678f;
  report("b1. both at 45 deg, 2.2 m apart across: no touch (x and z ranges overlap)", apart(box(0, 0, q), box(w, -w, q)));
  const float w2 = 1.9f * 0.70710678f;
  report("b2. both at 45 deg, 1.9 m apart across: touch", touch(box(0, 0, q), box(w2, -w2, q)));

  // One square-ish box at 45 deg next to an axis box: the corner of the turned one points at the other.
  // Turned box half size 1 x 1: its corner reaches sqrt(2) = 1.414 m from its centre along x.
  report("c1. a 45 deg 2x2 box whose corner stops 0.1 m short of an axis box: no touch",
         apart(box(0, 0, 0, 1.0f, 1.0f), box(1.0f + 1.4142136f + 0.1f, 0, q, 1.0f, 1.0f)));
  report("c2. the same corner 0.1 m into the axis box: touch",
         touch(box(0, 0, 0, 1.0f, 1.0f), box(1.0f + 1.4142136f - 0.1f, 0, q, 1.0f, 1.0f)));

  report("d1. a T: one box across the other's nose: touch", touch(box(0, 0, 0), box(0, 2.5f, 1.5707963f)));
  report("d2. a small box (a person) inside a big one: touch", touch(box(0, 0, 0), box(0.2f, 0.5f, 0.3f, 0.3f, 0.3f)));

  GroundBox high = box(0, 0, 0);
  high.yTop = -8.0f;      // a box from 6.5 m to 8 m up: on a bridge above
  high.yBottom = -6.5f;
  report("e1. the same place from above, one 6.5 m higher: no touch", apart(box(0, 0, 0), high));
  high.yBottom = -1.5f;   // now its bottom is exactly the other's top
  report("e2. heights meet exactly: touch", touch(box(0, 0, 0), high));

  // groundBoxOf: a box turned 90 deg (length along +x), centre (5, -0.8, 7), half size 1 x 0.8 x 2.
  PathEntry e = PathEntry();
  e.boxToWorld.R[0][2] = 1.0f;  e.boxToWorld.R[1][1] = 1.0f;  e.boxToWorld.R[2][0] = -1.0f;
  e.boxToWorld.t[0] = 5.0f; e.boxToWorld.t[1] = -0.8f; e.boxToWorld.t[2] = 7.0f;
  ObjectShape s;
  s.halfSize[0] = 1.0f; s.halfSize[1] = 0.8f; s.halfSize[2] = 2.0f;
  const GroundBox g = groundBoxOf(e, s);
  report("f1. groundBoxOf: centre, length axis +x, half sizes, heights -1.6 to 0",
         g.x == 5.0f && g.z == 7.0f && fabsf(g.dirX - 1.0f) < 1e-6f && fabsf(g.dirZ) < 1e-6f &&
         g.halfWidth == 1.0f && g.halfLength == 2.0f && fabsf(g.yTop + 1.6f) < 1e-6f && fabsf(g.yBottom) < 1e-6f);

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
