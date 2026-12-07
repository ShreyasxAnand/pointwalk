// CPU test: leaderOnPath (sim/leader.h): the first road user a car would touch going forward along its own path.

#include <cmath>
#include <cstdio>
#include <vector>
#include "../sim/leader.h"   // RoadUser, Leader, leaderOnPath
#include "../sim/paths.h"    // pathDistances

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

// A path entry with its box centre at (x, 0, z), its length axis turned `yaw` radians from world z towards x.
PathEntry at(float x, float z, float yaw) {
  PathEntry e = PathEntry();
  e.boxToWorld.R[0][0] = cosf(yaw);
  e.boxToWorld.R[0][2] = sinf(yaw);
  e.boxToWorld.R[1][1] = 1.0f;
  e.boxToWorld.R[2][0] = -sinf(yaw);
  e.boxToWorld.R[2][2] = cosf(yaw);
  e.boxToWorld.t[0] = x;
  e.boxToWorld.t[2] = z;
  return e;
}

// A road user 2 m wide, 4 m long, 1.5 m high at (x, z), length axis turned `yaw`, moving at (vx, vz) m/s.
RoadUser user(float x, float z, float yaw = 0.0f, float vx = 0.0f, float vz = 0.0f) {
  RoadUser u;
  u.box.x = x;
  u.box.z = z;
  u.box.dirX = sinf(yaw);
  u.box.dirZ = cosf(yaw);
  u.box.halfWidth = 1.0f;
  u.box.halfLength = 2.0f;
  u.box.yTop = -0.75f;
  u.box.yBottom = 0.75f;
  u.vx = vx;
  u.vz = vz;
  return u;
}

const float halfPi = 1.5707964f;
const float lookAhead = 50.0f, stride = 0.25f;

int main() {
  // 100 m straight along z, an entry every metre. My car: 2 m wide, 4 m long, at 10 m along.
  std::vector<PathEntry> straight;
  for (int i = 0; i <= 100; i++) straight.push_back(at(0, static_cast<float>(i), 0));
  std::vector<float> d;
  pathDistances(straight.data(), 101, d);
  const float halfSize[3] = {1.0f, 0.75f, 2.0f};
  auto ask = [&](const std::vector<PathEntry>& path, const std::vector<float>& distances, float s, const std::vector<RoadUser>& others) {
    return leaderOnPath(path.data(), distances.data(), static_cast<int>(path.size()), halfSize, s,
                        others.data(), static_cast<int>(others.size()), lookAhead, stride);
  };

  Leader l = ask(straight, d, 10, {});
  report("a1. nobody: index -1", l.index == -1);

  // Centres 20 m apart, 2 m of each car between them: 16 m of clear road.
  l = ask(straight, d, 10, {user(0, 30, 0, 0, 3)});
  report("b1. a car ahead in my lane: it is the leader", l.index == 0);
  report("b2. the gap is the clear road, 16 m, to within one stride", l.gap > 16.0f - stride - 0.01f && l.gap <= 16.01f);
  report("b3. its speed along my path: 3", fabsf(l.speed - 3.0f) < 1e-4f);

  report("c1. a car behind me: nobody", ask(straight, d, 10, {user(0, 0)}).index == -1);
  report("c2. a car beside me, 3 m to the side: nobody", ask(straight, d, 10, {user(3, 10)}).index == -1);
  report("c3. a car ahead in the next lane, 3.5 m to the side: nobody", ask(straight, d, 10, {user(3.5f, 30, 3.1415927f, 0, -10)}).index == -1);
  report("c4. a car ahead past the look-ahead: nobody", ask(straight, d, 10, {user(0, 80)}).index == -1);
  report("c5. a car on my path 10 m above it (a bridge): nobody", [&] {
    RoadUser high = user(0, 30);
    high.box.yTop = -10.75f;
    high.box.yBottom = -9.25f;
    return ask(straight, d, 10, {high}).index == -1;
  }());

  l = ask(straight, d, 10, {user(0, 50), user(0, 30), user(3.5f, 20)});
  report("d1. two ahead and one in the next lane: the nearer one in my lane", l.index == 1);

  // A car across my path (its length along x), driving along x: it blocks, and does not move along my path.
  l = ask(straight, d, 10, {user(0, 40, halfPi, 5, 0)});
  report("e1. a crossing car on my path: the leader", l.index == 0);
  report("e2. its speed along my path: 0", fabsf(l.speed) < 1e-3f);
  // My half length 2 + its half width 1 = 3 m of the 30 m between centres: 27 m clear.
  report("e3. the gap: 27 m to within one stride", l.gap > 27.0f - stride - 0.01f && l.gap <= 27.01f);

  l = ask(straight, d, 10, {user(0, 30, 3.1415927f, 0, -8)});
  report("f1. a car coming at me on my path: the leader, speed along my path not below 0", l.index == 0 && l.speed == 0.0f);

  // A box that already touches mine (a trailer, box noise) is not something to brake for.
  l = ask(straight, d, 10, {user(0, 13)});
  report("g1. a box touching mine now: nobody", l.index == -1);
  l = ask(straight, d, 10, {user(0, 13), user(0, 30)});
  report("g2. the same, and a car ahead: the car ahead", l.index == 1);

  // My path ends 10 m on; the car is past the end.
  std::vector<PathEntry> shortPath(straight.begin(), straight.begin() + 21);
  std::vector<float> shortD;
  pathDistances(shortPath.data(), 21, shortD);
  report("h1. a car past the end of my path: nobody", ask(shortPath, shortD, 10, {user(0, 30)}).index == -1);

  // 20 m along z, then a right turn and 40 m along x.
  std::vector<PathEntry> corner;
  for (int i = 0; i <= 20; i++) corner.push_back(at(0, static_cast<float>(i), 0));
  for (int i = 1; i <= 40; i++) corner.push_back(at(static_cast<float>(i), 20, halfPi));
  std::vector<float> cornerD;
  pathDistances(corner.data(), static_cast<int>(corner.size()), cornerD);
  l = ask(corner, cornerD, 5, {user(0, 40), user(20, 20, halfPi, 2, 0)});
  report("i1. my path turns: the car round the corner, not the one straight on", l.index == 1);
  report("i2. its speed along my path there: 2", fabsf(l.speed - 2.0f) < 1e-3f);
  // 15 m to the corner + 20 m after it = 35 m between centres, 2 m of each car: 31 m clear.
  report("i3. the gap is measured along the path: 31 m to within one stride", l.gap > 31.0f - stride - 0.01f && l.gap <= 31.01f);

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
