// CPU test: pullPixel and pushPixel (hole filling), hand cases, then the whole
// pull-push chain on a sparse 64 x 48 picture.
#include <cstdio>
#include <vector>
#include "../fill.h"   // pullPixel, pushPixel, fillEmptyDepth, Color

int failures = 0;

void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

bool sameColor(Color a, Color b) { return a.r == b.r && a.g == b.g && a.b == b.b; }
bool isEmpty(float depth) { return depth >= fillEmptyDepth; }

const Color red{201, 0, 0}, blue{0, 0, 100}, post{50, 60, 70}, post2{70, 80, 90}, building{200, 200, 200};
const float E = fillEmptyDepth;

// Pull parent (0, 0) from one 2x2 block given row by row.
void pull2x2(const Color c[4], const float d[4], Color& color, float& depth) {
  pullPixel(c, d, 2, 2, 0, 0, color, depth);
}

// The whole chain: pull down to 1 x 1, push back up. Level 0 is changed in place.
void fillCPU(std::vector<Color>& color0, std::vector<float>& depth0, int W, int H) {
  std::vector<std::vector<Color>> color{color0};
  std::vector<std::vector<float>> depth{depth0};
  std::vector<int> w{W}, h{H};
  while (w.back() > 1 || h.back() > 1) {
    const int cw = w.back(), ch = h.back(), pw = (cw + 1) / 2, ph = (ch + 1) / 2;
    std::vector<Color> pc(pw * ph);
    std::vector<float> pd(pw * ph);
    for (int r = 0; r < ph; r++)
      for (int c = 0; c < pw; c++)
        pullPixel(color.back().data(), depth.back().data(), cw, ch, r, c, pc[r * pw + c], pd[r * pw + c]);
    color.push_back(pc); depth.push_back(pd); w.push_back(pw); h.push_back(ph);
  }
  for (int L = (int)w.size() - 2; L >= 0; L--)
    for (int r = 0; r < h[L]; r++)
      for (int c = 0; c < w[L]; c++)
        pushPixel(color[L + 1].data(), depth[L + 1].data(), w[L + 1], h[L + 1], r, c,
                  color[L][r * w[L] + c], depth[L][r * w[L] + c]);
  color0 = color[0];
  depth0 = depth[0];
}

int main() {
  Color color;
  float depth;

  // ---- pullPixel ----
  {
    const Color c[4] = {red, {}, {}, blue};
    const float d[4] = {5.0f, E, E, 5.0f};
    pull2x2(c, d, color, depth);
    report("p1. red, empty, empty, blue (same depth): average (101, 0, 50), rounded to nearest",
           sameColor(color, Color{101, 0, 50}) && depth == 5.0f);
  }
  {
    const Color c[4] = {post, building, building, building};
    const float d[4] = {3.0f, 40.0f, 40.0f, 40.0f};
    pull2x2(c, d, color, depth);
    report("p2. one post dot (3 m), three building dots (40 m): post only, depth 3", sameColor(color, post) && depth == 3.0f);
  }
  {
    const Color c[4] = {post, post2, building, building};
    const float d[4] = {3.1f, 3.0f, 40.0f, 40.0f};
    pull2x2(c, d, color, depth);
    report("p3. two post dots (3.1, 3.0 m), two building: the posts averaged, depth 3.0 (the nearest)",
           sameColor(color, Color{60, 70, 80}) && depth == 3.0f);
  }
  {
    const Color c[4] = {post, post2, {}, {}};
    const float d[4] = {3.0f, 3.5f, E, E};
    pull2x2(c, d, color, depth);
    report("p4. 3.0 and 3.5 m: 3.5 is past the 10% margin, so post only", sameColor(color, post) && depth == 3.0f);
  }
  {
    const Color c[4] = {red, red, red, red};
    const float d[4] = {E, E, E, E};
    pull2x2(c, d, color, depth);
    report("p5. four empty children: parent empty", isEmpty(depth));
  }
  {
    // A 5 x 2 level: parent (0, 2) has children in columns 4 and 5; column 5 is outside.
    std::vector<Color> c(10, building);
    std::vector<float> d(10, 7.0f);
    c[4] = blue;  d[4] = 2.0f;    // row 0, column 4
    c[9] = red;   d[9] = 2.0f;    // row 1, column 4
    pullPixel(c.data(), d.data(), 5, 2, 0, 2, color, depth);
    report("p6. edge of an odd-width level: only columns inside the level count",
           sameColor(color, Color{101, 0, 50}) && depth == 2.0f);
  }

  // ---- pushPixel ----
  {
    const Color parent[1] = {blue};
    const float parentDepth[1] = {6.0f};
    color = Color{0, 0, 0};
    depth = E;
    pushPixel(parent, parentDepth, 1, 1, 1, 1, color, depth);
    report("q1. empty pixel (1, 1) takes its parent (0, 0): blue at 6 m", sameColor(color, blue) && depth == 6.0f);
    color = red;
    depth = 9.0f;
    pushPixel(parent, parentDepth, 1, 1, 0, 1, color, depth);
    report("q2. a pixel with a dot is left as it is", sameColor(color, red) && depth == 9.0f);
  }
  {
    // Parent level 3 wide: pixel (3, 5) belongs to parent (1, 2).
    std::vector<Color> parent(6, building);
    std::vector<float> parentDepth(6, 50.0f);
    parent[1 * 3 + 2] = post;
    parentDepth[1 * 3 + 2] = 3.0f;
    color = Color{0, 0, 0};
    depth = E;
    pushPixel(parent.data(), parentDepth.data(), 3, 2, 3, 5, color, depth);
    report("q3. pixel (3, 5) reads parent (1, 2)", sameColor(color, post) && depth == 3.0f);
  }

  {
    // Parents 2 x 1: [red 5 m][blue 5 m]. Child (0, 1) of a 4 x 2 level sits 3:1 toward red.
    const Color parent[2] = {red, blue};
    const float parentDepth[2] = {5.0f, 5.0f};
    color = Color{0, 0, 0};
    depth = E;
    pushPixel(parent, parentDepth, 2, 1, 0, 1, color, depth);
    report("q4. smooth: weights 9 (red) and 3 (blue): (151, 0, 25)", sameColor(color, Color{151, 0, 25}) && depth == 5.0f);
  }
  {
    const Color parent[2] = {post, building};
    const float parentDepth[2] = {3.0f, 40.0f};
    color = Color{0, 0, 0};
    depth = E;
    pushPixel(parent, parentDepth, 2, 1, 0, 2, color, depth);
    report("q5. depth-aware: a building parent behind a post parent is left out", sameColor(color, post) && depth == 3.0f);
  }
  {
    const Color parent[2] = {red, blue};
    const float parentDepth[2] = {5.0f, E};
    color = Color{0, 0, 0};
    depth = E;
    pushPixel(parent, parentDepth, 2, 1, 0, 1, color, depth);
    report("q6. an empty parent is left out of the blend", sameColor(color, red) && depth == 5.0f);
  }

  {
    // Parents 2 x 1: [empty][blue]. Child (0, 1) belongs to the empty parent (0, 0).
    const Color parent[2] = {Color{0, 0, 0}, blue};
    const float parentDepth[2] = {E, 5.0f};
    color = Color{0, 0, 0};
    depth = E;
    pushPixel(parent, parentDepth, 2, 1, 0, 1, color, depth);
    report("q7. own parent empty: stays empty, even with a filled neighbour parent", isEmpty(depth));
  }

  // ---- the whole chain ----
  {
    const int W = 64, H = 48;
    std::vector<Color> c(W * H, Color{0, 0, 0});
    std::vector<float> d(W * H, E);
    unsigned int seed = 7u;
    int dots = 0;
    for (int k = 0; k < W * H; k++) {
      seed = seed * 1664525u + 1013904223u;
      if ((seed >> 24) < 26) {   // about 10% of the pixels get a dot
        c[k] = Color{(unsigned char)(seed >> 3), (unsigned char)(seed >> 11), (unsigned char)(seed >> 17)};
        d[k] = 1.0f + (seed % 4000) / 100.0f;
        dots++;
      }
    }
    std::vector<Color> before = c;
    std::vector<float> beforeDepth = d;
    fillCPU(c, d, W, H);
    int empty = 0, changed = 0;
    for (int k = 0; k < W * H; k++) {
      empty += isEmpty(d[k]);
      if (!isEmpty(beforeDepth[k]) && (!sameColor(c[k], before[k]) || d[k] != beforeDepth[k])) changed++;
    }
    printf("      %d of %d pixels had a dot; %d empty after; %d dots changed\n", dots, W * H, empty, changed);
    report("f1. after pull-push no pixel is empty", empty == 0 && dots > 0);
    report("f2. every pixel that had a dot keeps its colour and depth", changed == 0);
  }

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
