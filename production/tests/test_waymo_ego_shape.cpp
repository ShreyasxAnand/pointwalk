// CPU test: waymoEgoShape: our own vehicle as a box for drawing: centre 1.46 m ahead of Waymo's
// vehicle origin, 5.22 m long, 2.05 m wide; the box's length is along forward (our z).

#include <cmath>
#include <cstdio>
#include "../adapters/waymo_adapter.h"   // waymoEgoShape

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

bool near(float a, float b) { return fabsf(a - b) < 1e-5f; }

int main() {
  ObjectBox box;
  waymoEgoShape(box);
  Transform boxToVehicle;
  invertTransform(box.vehicleToBox, boxToVehicle);

  float x, y, z;
  applyTransform(0.0f, 0.0f, 0.0f, boxToVehicle, x, y, z);
  report("a1. the box centre is 1.46 m forward (our z), not left or right", near(x, 0.0f) && near(z, 1.46f));
  applyTransform(0.0f, 0.0f, 1.0f, boxToVehicle, x, y, z);
  report("a2. the box's length axis (its z) points forward", near(x, 0.0f) && near(z, 2.46f));
  applyTransform(1.0f, 0.0f, 0.0f, boxToVehicle, x, y, z);
  report("a3. the box's width axis (its x) points right", near(x, 1.0f) && near(z, 1.46f));
  report("a4. half length 2.61 m: from -1.15 to +4.07 m", near(box.halfSize[2], 2.61f));
  report("a5. half width 1.025 m: the side lasers' span", near(box.halfSize[0], 1.025f));
  report("a6. type is objectEgo", box.type == objectEgo);

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
