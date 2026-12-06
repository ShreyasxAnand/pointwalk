// CPU test: borrowColors: a grey dot takes the colour of the nearest dot that is not grey, within the
// radius. Hand cases, then 30,000 random dots against a check of every pair.

#include <cstdio>
#include <cstring>
#include <vector>
#include "../generic/borrow_color.h"   // borrowColors, isGrey, borrowColorRadius

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

bool same(Color a, Color b) { return a.r == b.r && a.g == b.g && a.b == b.b; }

const Color grey = {90, 90, 90}, red = {200, 30, 20}, green = {10, 180, 40}, blue = {5, 15, 220};

int main() {
  report("the radius is 0.05 m", borrowColorRadius == 0.05f);
  report("isGrey: (90, 90, 90) is grey, (90, 90, 91) is not", isGrey(grey) && !isGrey(Color{90, 90, 91}));

  // ---- a. hand cases, radius 0.05 m ----
  {
    std::vector<Point> pts = {{1.0f, 2.0f, 3.0f}, {1.03f, 2.0f, 3.0f}};
    std::vector<Color> colors = {grey, red};
    const size_t n = borrowColors(pts, colors, 0.05f);
    report("a1. a grey dot 3 cm from a red one turns red; 1 dot changed", same(colors[0], red) && same(colors[1], red) && n == 1);
  }
  {
    std::vector<Point> pts = {{1.0f, 2.0f, 3.0f}, {1.06f, 2.0f, 3.0f}};
    std::vector<Color> colors = {grey, red};
    const size_t n = borrowColors(pts, colors, 0.05f);
    report("a2. 6 cm away is too far: it stays grey; 0 changed", same(colors[0], grey) && n == 0);
  }
  {
    std::vector<Point> pts = {{0.0f, 0.0f, 0.0f}, {0.04f, 0.0f, 0.0f}, {0.0f, -0.02f, 0.0f}, {0.0f, 0.0f, 0.03f}};
    std::vector<Color> colors = {grey, red, green, blue};
    borrowColors(pts, colors, 0.05f);
    report("a3. three coloured dots in reach (4, 2, 3 cm): the nearest one's colour, green", same(colors[0], green));
  }
  {
    // The grey dot sits at a cell corner; the red dot is in the cell diagonally across, 1.7 cm away.
    std::vector<Point> pts = {{0.001f, 0.001f, 0.001f}, {-0.009f, -0.009f, -0.009f}};
    std::vector<Color> colors = {grey, red};
    borrowColors(pts, colors, 0.05f);
    report("a4. the nearest coloured dot is in a neighbouring cell, across a corner: found", same(colors[0], red));
  }
  {
    std::vector<Point> pts = {{-50.02f, 3.0f, -120.0f}, {-50.0f, 3.0f, -120.0f}};
    std::vector<Color> colors = {red, grey};
    borrowColors(pts, colors, 0.05f);
    report("a5. negative coordinates, the coloured dot first in the list: found", same(colors[1], red));
  }
  {
    // A chain of grey dots 3 cm apart leading away from one red dot.
    std::vector<Point> pts = {{0.0f, 0, 0}, {0.03f, 0, 0}, {0.06f, 0, 0}, {0.09f, 0, 0}};
    std::vector<Color> colors = {red, grey, grey, grey};
    const size_t n = borrowColors(pts, colors, 0.05f);
    report("a6. colour is not passed on from a dot that borrowed it: only the dot 3 cm from the red one changes",
           same(colors[1], red) && same(colors[2], grey) && same(colors[3], grey) && n == 1);
  }
  {
    std::vector<Point> pts = {{0.0f, 0, 0}, {0.02f, 0, 0}, {-0.02f, 0, 0}};
    std::vector<Color> colors = {grey, blue, red};
    borrowColors(pts, colors, 0.05f);
    report("a7. two coloured dots at the same distance: the one earlier in the list, blue", same(colors[0], blue));
  }
  {
    std::vector<Point> pts = {{0.0f, 0, 0}, {0.01f, 0, 0}};
    std::vector<Color> colors = {red, green};
    const size_t n = borrowColors(pts, colors, 0.05f);
    report("a8. coloured dots are never changed", same(colors[0], red) && same(colors[1], green) && n == 0);
  }
  {
    std::vector<Point> pts = {{0.0f, 0, 0}, {0.01f, 0, 0}};
    std::vector<Color> colors = {grey, Color{40, 40, 40}};
    report("a9. only grey dots: nothing changes", borrowColors(pts, colors, 0.05f) == 0 && same(colors[0], grey));
    std::vector<Point> noPts;
    std::vector<Color> noColors;
    report("a10. no dots: 0 changed", borrowColors(noPts, noColors, 0.05f) == 0);
  }
  {
    std::vector<Point> pts = {{0.0f, 0, 0}, {0.3f, 0, 0}};
    std::vector<Color> colors = {grey, red};
    borrowColors(pts, colors, 0.5f);
    report("a11. radius 0.5 m: a red dot 30 cm away is in reach", same(colors[0], red));
  }

  // ---- b. 30,000 random dots in a 2 m cube, 40% grey, against every pair ----
  const int N = 30000;
  std::vector<Point> pts(N);
  std::vector<Color> colors(N);
  unsigned int seed = 97531u;
  auto next = [&seed]() { seed = seed * 1664525u + 1013904223u; return (seed >> 8) * (1.0f / 16777216.0f); };
  for (int i = 0; i < N; i++) {
    pts[i] = Point{-1.0f + 2.0f * next(), -1.0f + 2.0f * next(), 40.0f + 2.0f * next()};
    const unsigned char v = (unsigned char)(255 * next());
    colors[i] = next() < 0.4f ? Color{v, v, v} : Color{v, (unsigned char)(v + 1 + (int)(100 * next())), (unsigned char)(255 * next())};
  }
  std::vector<Color> want = colors;
  size_t wantChanged = 0;
  const float r2 = borrowColorRadius * borrowColorRadius;
  for (int i = 0; i < N; i++) {
    if (!isGrey(colors[i])) continue;
    int best = -1;
    float bestD2 = 0.0f;
    for (int j = 0; j < N; j++) {
      if (isGrey(colors[j])) continue;
      const float dx = pts[j].x - pts[i].x, dy = pts[j].y - pts[i].y, dz = pts[j].z - pts[i].z;
      const float d2 = dx * dx + dy * dy + dz * dz;
      if (d2 <= r2 && (best < 0 || d2 < bestD2)) { best = j; bestD2 = d2; }
    }
    if (best >= 0) { want[i] = colors[best]; wantChanged++; }
  }
  std::vector<Color> one = colors, eight = colors;
  const size_t changedOne = borrowColors(pts, one, borrowColorRadius, 1);
  const size_t changedEight = borrowColors(pts, eight, borrowColorRadius, 8);
  int differOne = 0, differEight = 0, greyBefore = 0;
  for (int i = 0; i < N; i++) {
    differOne += !same(one[i], want[i]);
    differEight += !same(eight[i], want[i]);
    greyBefore += isGrey(colors[i]);
  }
  printf("      %d dots, %d grey; every-pair check gives %zu a colour\n", N, greyBefore, wantChanged);
  printf("      1 thread: %d of %d differ, %zu changed; 8 threads: %d of %d differ, %zu changed\n",
         differOne, N, changedOne, differEight, N, changedEight);
  report("b. 30,000 random dots: the same colours as checking every pair, with 1 thread and with 8",
         differOne == 0 && differEight == 0 && changedOne == wantChanged && changedEight == wantChanged && wantChanged > 100);

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
