// CPU test: pixelUp (how far above the horizon a pixel looks) and skyColor.

#include <cmath>
#include <cstdio>
#include "../generic/geometry.h"   // pixelUp, skyColor, skyHorizon, skyZenith, setPose

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

bool close(float a, float b) { return fabsf(a - b) < 1e-5f; }
bool same(Color a, Color b) { return a.r == b.r && a.g == b.g && a.b == b.b; }

// The viewer's lens at the origin, turned by yaw and tilted by pitch (radians, up positive, as setPose).
CameraModel camera(float yaw, float pitch) {
  CameraModel cam;
  cam.width = 640;
  cam.height = 480;
  cam.fx = 500.0f;
  cam.fy = 500.0f;
  cam.cx = 320.0f;
  cam.cy = 240.0f;
  setPose(cam.toCamera, 3.0f, -2.0f, 7.0f, yaw, pitch);
  return cam;
}

int main() {
  const float s45 = 0.70710678f;

  // ---- a. pixelUp: the sine of the angle above the horizon ----
  report("a1. level camera, the centre of the picture looks at the horizon: 0", close(pixelUp(320.0f, 240.0f, camera(0, 0)), 0.0f));
  report("a2. level camera, 500 pixels above the centre looks 45 deg up: 0.7071", close(pixelUp(320.0f, -260.0f, camera(0, 0)), s45));
  report("a3. level camera, 500 pixels below the centre looks 45 deg down: -0.7071", close(pixelUp(320.0f, 740.0f, camera(0, 0)), -s45));
  report("a4. level camera, 500 pixels right of the centre still looks at the horizon: 0", close(pixelUp(820.0f, 240.0f, camera(0, 0)), 0.0f));
  report("a5. turning the camera changes nothing: yaw 1.3, 500 pixels above the centre: 0.7071", close(pixelUp(320.0f, -260.0f, camera(1.3f, 0)), s45));
  report("a6. camera tilted 0.5 rad up, the centre looks 0.5 rad up: sin(0.5)", close(pixelUp(320.0f, 240.0f, camera(0.4f, 0.5f)), sinf(0.5f)));
  report("a7. camera tilted 0.5 rad down, the centre looks 0.5 rad down: -sin(0.5)", close(pixelUp(320.0f, 240.0f, camera(0, -0.5f)), -sinf(0.5f)));
  report("a8. camera tilted 45 deg up, 500 pixels above the centre looks straight up: 1", close(pixelUp(320.0f, -260.0f, camera(2.0f, 0.78539816f)), 1.0f));

  // ---- b. skyColor ----
  report("b1. at the horizon: skyHorizon", same(skyColor(0.0f), skyHorizon));
  report("b2. straight up: skyZenith", same(skyColor(1.0f), skyZenith));
  report("b3. below the horizon: skyHorizon", same(skyColor(-0.6f), skyHorizon));
  const Color half = skyColor(0.5f);
  report("b4. halfway: each channel halfway between the two, rounded",
         half.r == (unsigned char)(0.5f * (skyHorizon.r + skyZenith.r) + 0.5f) &&
         half.g == (unsigned char)(0.5f * (skyHorizon.g + skyZenith.g) + 0.5f) &&
         half.b == (unsigned char)(0.5f * (skyHorizon.b + skyZenith.b) + 0.5f));
  report("b5. the sky gets darker blue going up: red falls from horizon to zenith", skyColor(0.2f).r > skyColor(0.8f).r);

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
