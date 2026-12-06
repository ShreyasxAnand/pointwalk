#ifndef POINTWALK_FILL_H
#define POINTWALK_FILL_H

// Hole filling (depth-aware pull-push), moved out of production on 2026-12-05.
// Uses production's headers: compile with -I<repo>/production.
#include "generic/color.h"         // Color
#include "generic/cpu_and_gpu.h"   // HD

// A pixel with depth >= fillEmptyDepth has no dot. Pull keeps children within
// fillDepthMargin (a share, 0.1 = 10%) of the nearest child's depth.
const float fillEmptyDepth = 1e30f;
const float fillDepthMargin = 0.1f;

// Pull: parent (r, c) from its 2x2 children (2r..2r+1, 2c..2c+1) in a childW x childH level.
// Children outside the level or empty are skipped; colour = rounded average of the kept ones.
HD inline void pullPixel(const Color* childColor, const float* childDepth, int childW, int childH,
                         int r, int c, Color& color, float& depth)
{
  // 1. The nearest depth among the children that exist and have a dot.
  float nearest = fillEmptyDepth;
  for (int dr = 0; dr < 2; dr++)
    for (int dc = 0; dc < 2; dc++) {
      const int cr = 2 * r + dr, cc = 2 * c + dc;
      if (cr >= childH || cc >= childW) continue;   // outside an odd-sized level
      const float d = childDepth[cr * childW + cc];
      if (d < nearest) nearest = d;
    }
  color = Color{0, 0, 0};
  depth = fillEmptyDepth;
  if (nearest >= fillEmptyDepth) return;            // all four empty: the parent is empty too

  // 2. Average the children within the margin of the nearest; the rest are behind it.
  const float limit = nearest * (1.0f + fillDepthMargin);
  int sumR = 0, sumG = 0, sumB = 0, n = 0;
  for (int dr = 0; dr < 2; dr++)
    for (int dc = 0; dc < 2; dc++) {
      const int cr = 2 * r + dr, cc = 2 * c + dc;
      if (cr >= childH || cc >= childW) continue;
      const int k = cr * childW + cc;
      if (childDepth[k] > limit) continue;           // empty (1e30) or behind the nearest
      sumR += childColor[k].r;
      sumG += childColor[k].g;
      sumB += childColor[k].b;
      n++;
    }
  color = Color{(unsigned char)((sumR + n / 2) / n), (unsigned char)((sumG + n / 2) / n),
                (unsigned char)((sumB + n / 2) / n)};   // rounded to nearest
  depth = nearest;
}

// Push: an empty pixel (r, c) whose own parent (r / 2, c / 2) has a colour blends its 4 nearest parents
// (weights 9, 3, 3, 1); empty, outside or behind (past the margin) parents are skipped.
HD inline void pushPixel(const Color* parentColor, const float* parentDepth, int parentW, int parentH,
                         int r, int c, Color& color, float& depth)
{
  if (depth < fillEmptyDepth) return;                // has a dot (or was filled by pull): keep it
  const int pr[2] = {r / 2, r / 2 + (r % 2 ? 1 : -1)};   // the parent row, then the one toward r
  const int pc[2] = {c / 2, c / 2 + (c % 2 ? 1 : -1)};
  const int axisWeight[2] = {3, 1};                  // a child sits 3:1 toward its own parent
  if (parentDepth[pr[0] * parentW + pc[0]] >= fillEmptyDepth) return;   // own parent empty: stay empty

  // 1. The nearest depth among the parents that exist and have a dot.
  float nearest = fillEmptyDepth;
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 2; j++) {
      if (pr[i] < 0 || pr[i] >= parentH || pc[j] < 0 || pc[j] >= parentW) continue;
      const float d = parentDepth[pr[i] * parentW + pc[j]];
      if (d < nearest) nearest = d;
    }
  if (nearest >= fillEmptyDepth) return;            // no parent has a colour: stay empty

  // 2. Weighted average of the parents within the margin of the nearest (whole-number weights).
  const float limit = nearest * (1.0f + fillDepthMargin);
  int sumR = 0, sumG = 0, sumB = 0, total = 0;
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 2; j++) {
      if (pr[i] < 0 || pr[i] >= parentH || pc[j] < 0 || pc[j] >= parentW) continue;
      const int k = pr[i] * parentW + pc[j];
      if (parentDepth[k] > limit) continue;
      const int w = axisWeight[i] * axisWeight[j];   // 9, 3, 3 or 1
      sumR += w * parentColor[k].r;
      sumG += w * parentColor[k].g;
      sumB += w * parentColor[k].b;
      total += w;
    }
  color = Color{(unsigned char)((sumR + total / 2) / total), (unsigned char)((sumG + total / 2) / total),
                (unsigned char)((sumB + total / 2) / total)};   // rounded to nearest
  depth = nearest;
}

#endif
