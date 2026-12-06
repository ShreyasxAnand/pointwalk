// CPU test: pathIsParked: a vehicle or sign whose box centre stays near its first place.

#include <cstdio>
#include <vector>
#include "../generic/worldstate.h"   // pathIsParked, parkedMaxEndToEnd, parkedMaxExcursion

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

// A path with one entry per centre (world, metres), 0.1 s apart; every box is turned a quarter turn.
std::vector<PathEntry> pathThrough(const std::vector<Point>& centres) {
  std::vector<PathEntry> entries(centres.size());
  for (size_t i = 0; i < centres.size(); i++) {
    PathEntry e = PathEntry();
    e.frame = static_cast<int>(i);
    e.time = 0.1 * static_cast<double>(i);
    e.boxToWorld.R[0][2] = 1.0f;
    e.boxToWorld.R[1][1] = 1.0f;
    e.boxToWorld.R[2][0] = -1.0f;
    e.boxToWorld.t[0] = centres[i].x;
    e.boxToWorld.t[1] = centres[i].y;
    e.boxToWorld.t[2] = centres[i].z;
    entries[i] = e;
  }
  return entries;
}

bool parked(const std::vector<Point>& centres, int type) {
  const std::vector<PathEntry> path = pathThrough(centres);
  return pathIsParked(path.data(), static_cast<int>(path.size()), type);
}

int main() {
  report("the limits are 0.5 m end to end and 0.6 m excursion", parkedMaxEndToEnd == 0.5f && parkedMaxExcursion == 0.6f);

  // ---- a. vehicles that are parked ----
  report("a1. a vehicle that never moves is parked", parked({{100, -1, 50}, {100, -1, 50}, {100, -1, 50}}, objectVehicle));
  report("a2. a vehicle seen once is parked", parked({{100, -1, 50}}, objectVehicle));
  report("a3. a vehicle that wanders 0.3 m and comes back to 0.1 m is parked",
         parked({{100, -1, 50}, {100.3f, -1, 50}, {100, -1, 50.25f}, {100.1f, -1, 50}}, objectVehicle));
  report("a4. far from the world's origin, ending 0.4 m away: parked",
         parked({{-900, 3, 2000}, {-900, 3, 2000.2f}, {-900, 3, 2000.4f}}, objectVehicle));

  // ---- b. vehicles that are not ----
  report("b1. a vehicle that drives 5 m is not parked",
         !parked({{100, -1, 50}, {100, -1, 52.5f}, {100, -1, 55}}, objectVehicle));
  report("b2. ending 0.55 m away (excursion 0.55 m): not parked",
         !parked({{100, -1, 50}, {100.25f, -1, 50}, {100.55f, -1, 50}}, objectVehicle));
  report("b3. out 0.7 m and back to the start: not parked",
         !parked({{100, -1, 50}, {100, -1, 50.7f}, {100, -1, 50}}, objectVehicle));
  report("b4. out 0.7 m sideways and up, measured in 3D, back to the start: not parked",
         !parked({{100, -1, 50}, {100.5f, -1.4f, 50.3f}, {100, -1, 50}}, objectVehicle));
  report("b5. out 0.55 m and back to 0.1 m: parked (under both limits)",
         parked({{100, -1, 50}, {100.55f, -1, 50}, {100.1f, -1, 50}}, objectVehicle));

  // ---- c. types ----
  const std::vector<Point> still = {{10, 0, 10}, {10, 0, 10}};
  report("c1. a sign that never moves is parked", parked(still, objectSign));
  report("c2. a pedestrian that never moves is not parked", !parked(still, objectPedestrian));
  report("c3. a cyclist that never moves is not parked", !parked(still, objectCyclist));
  report("c4. an unknown type (0) that never moves is not parked", !parked(still, 0));

  // ---- d. no entries ----
  report("d1. a vehicle with no entries is not parked", !pathIsParked(nullptr, 0, objectVehicle));

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
