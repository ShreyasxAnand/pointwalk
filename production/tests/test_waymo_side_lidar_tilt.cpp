// CPU test: waymoSideLidarTilt, a side lidar's beamMin and beamMax (Waymo: radians, up positive)
// -> one tilt per row (ours: radians, positive down, row 0 the top, each row at its slice centre).

#include <cmath>
#include <cstdio>
#include <vector>
#include "../adapters/waymo_adapter.h"   // waymoSideLidarTilt, WaymoLaserCalibration

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

// A side lidar calibration: no beam table, only the lowest and highest beam.
WaymoLaserCalibration sideLaser(double beamMin, double beamMax) {
  WaymoLaserCalibration c;
  c.laser = 2;
  c.beamMin = beamMin;
  c.beamMax = beamMax;
  for (int i = 0; i < 16; i++) c.extrinsic[i] = (i % 5 == 0) ? 1.0 : 0.0;
  return c;
}

// True if tilts has exactly the expected values, to 1e-6 rad; prints both when not.
bool sameTilts(const std::vector<float>& tilts, const std::vector<float>& expected) {
  bool ok = tilts.size() == expected.size();
  for (size_t i = 0; ok && i < tilts.size(); i++) ok = std::fabs(tilts[i] - expected[i]) < 1e-6f;
  if (!ok) {
    printf("  got     ");
    for (float t : tilts) printf(" %+.6f", t);
    printf("\n  expected");
    for (float t : expected) printf(" %+.6f", t);
    printf("\n");
  }
  return ok;
}

int main() {
  // beamMin -0.3, beamMax 0.1, 4 rows: slices 0.1 wide; centres (up positive) 0.05, -0.05, -0.15, -0.25.
  // Row 0 is the highest beam; ours is positive down, so its tilt is -0.05.
  {
    std::vector<float> tilts(9, 7.0f);   // wrong size and garbage: the function must resize and fill
    waymoSideLidarTilt(sideLaser(-0.3, 0.1), 4, tilts);
    report("4 rows: -0.05, 0.05, 0.15, 0.25", sameTilts(tilts, {-0.05f, 0.05f, 0.15f, 0.25f}));
  }

  // One row: its centre is the middle of the range, (-0.3 + 0.1) / 2 = -0.1 up, so 0.1 down.
  {
    std::vector<float> tilts;
    waymoSideLidarTilt(sideLaser(-0.3, 0.1), 1, tilts);
    report("1 row: 0.1", sameTilts(tilts, {0.1f}));
  }

  // A range entirely above the horizon: every tilt negative (up), row 0 the most negative.
  {
    std::vector<float> tilts;
    waymoSideLidarTilt(sideLaser(0.2, 0.6), 2, tilts);
    report("all up, 2 rows: -0.5, -0.3", sameTilts(tilts, {-0.5f, -0.3f}));
  }

  // Real size (200 rows): row 0 is half a slice below beamMax, the last row half a slice above beamMin,
  // and every step is (beamMax - beamMin) / 200.
  {
    const double lo = -1.5, hi = 0.5;
    const double step = (hi - lo) / 200;
    std::vector<float> tilts;
    waymoSideLidarTilt(sideLaser(lo, hi), 200, tilts);
    bool ok = tilts.size() == 200
           && std::fabs(tilts[0] - static_cast<float>(-(hi - step / 2))) < 1e-6f
           && std::fabs(tilts[199] - static_cast<float>(-(lo + step / 2))) < 1e-6f;
    for (int row = 1; ok && row < 200; row++)
      ok = std::fabs((tilts[row] - tilts[row - 1]) - static_cast<float>(step)) < 1e-5f;
    report("200 rows: ends half a slice in, even steps", ok);
  }

  printf(failures ? "%d FAILED\n" : "all passed\n", failures);
  return failures ? 1 : 0;
}
