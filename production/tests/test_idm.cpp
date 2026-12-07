// CPU test: idmAcceleration and stepCar (sim/idm.h).

#include <cmath>
#include <cstdio>
#include "../sim/idm.h"   // IdmSettings, idmAcceleration, stepCar

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

bool near(float a, float b) { return fabsf(a - b) < 1e-3f; }

int main() {
  const IdmSettings p = {10.0f, 1.5f, 2.0f, 1.5f, 2.0f};   // 10 m/s, 1.5 s, 2 m, 1.5 m/s^2, 2 m/s^2
  const float nobody = INFINITY;                           // the gap when there is no leader

  report("a1. free road, standing: full acceleration 1.5", near(idmAcceleration(0, nobody, 0, p), 1.5f));
  report("a2. free road at the desired speed: 0", near(idmAcceleration(10, nobody, 0, p), 0.0f));
  report("a3. free road above the desired speed: slows", idmAcceleration(12, nobody, 0, p) < 0.0f);

  report("b1. standing at the minimum gap behind a standing leader: 0", near(idmAcceleration(0, 2, 0, p), 0.0f));
  report("b2. standing at half the minimum gap: -4.5", near(idmAcceleration(0, 1, 0, p), -4.5f));
  report("b3. 10 m/s towards a standing leader 20 m ahead: -7.889", near(idmAcceleration(10, 20, 0, p), -7.889f));
  report("b4. 5 m/s, leader 10 m ahead pulling away at 15 m/s: 1.34625", near(idmAcceleration(5, 10, 15, p), 1.34625f));
  report("b5. 5 m/s behind a 5 m/s leader at 9.8116 m: steady, 0", fabsf(idmAcceleration(5, 9.8116f, 5, p)) < 2e-3f);

  float distance = 10.0f, speed = 5.0f;
  stepCar(distance, speed, 2.0f, 0.1f);
  report("c1. speed first: 5 + 2 * 0.1 = 5.2", near(speed, 5.2f));
  report("c2. then distance with the new speed: 10 + 5.2 * 0.1 = 10.52", near(distance, 10.52f));

  distance = 10.0f;
  speed = 0.1f;
  stepCar(distance, speed, -3.0f, 0.1f);
  report("d1. braking never goes backwards: speed 0", speed == 0.0f);
  report("d2. and the car stays where it was", near(distance, 10.0f));

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
