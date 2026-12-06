#ifndef POINTWALK_GENERIC_OBJECT_MIRROR_H
#define POINTWALK_GENERIC_OBJECT_MIRROR_H

// Host only: fill out vehicles by mirroring the better seen side across the box's centre line.

#include <vector>
#include "objectfile.h"   // ObjectSet, objectVehicle

struct MirrorCounts {
  int vehicles;        // vehicle shapes that had at least one dot off the centre line
  long long removed;   // dots of the thinner half, dropped
  long long added;     // mirror images made
};

// Every vehicle shape keeps the half (box x > 0 or x < 0) with more dots, the right one on a tie, and gets a
// copy of each of those dots at -x, same colour and step. The other half's dots go. Dots at x = 0 stay.
inline MirrorCounts mirrorVehicleDots(ObjectSet& set) {
  MirrorCounts counts = {0, 0, 0};
  for (ObjectShape& shape : set.shapes) {
    if (shape.type != objectVehicle) continue;
    long long right = 0, left = 0;
    for (const Point& p : shape.dots) {
      right += p.x > 0.0f;
      left += p.x < 0.0f;
    }
    if (right + left == 0) continue;
    const float keepSign = right >= left ? 1.0f : -1.0f;
    std::vector<Point> dots;
    std::vector<Color> colors;
    std::vector<int> steps;
    for (size_t i = 0; i < shape.dots.size(); i++) {
      const Point p = shape.dots[i];
      if (p.x * keepSign < 0.0f) {   // the thinner half
        counts.removed++;
        continue;
      }
      dots.push_back(p);
      colors.push_back(shape.colors[i]);
      steps.push_back(shape.steps[i]);
      if (p.x == 0.0f) continue;     // on the centre line: its mirror image is itself
      dots.push_back(Point{-p.x, p.y, p.z});
      colors.push_back(shape.colors[i]);
      steps.push_back(shape.steps[i]);   // next to its original, so steps stay sorted
      counts.added++;
    }
    shape.dots.swap(dots);
    shape.colors.swap(colors);
    shape.steps.swap(steps);
    counts.vehicles++;
  }
  return counts;
}

#endif
