// GPU test: dropInObjectBoxesKernel (production/generic/kernels.cuh) and
// its launcher dropInObjectBoxesGPU (production/generic/launch.cuh).
//
// a. The kernel on 12 hand-placed dots and two object boxes (one straight, one
//    turned 90 deg), margins 0 and 0.2. Expected ranges are written out by
//    hand. ranges has one guard slot past the end that must not change.
// b. The launcher: zero object boxes -> true, ranges unchanged (whether the
//    GPU was touched is not visible from here; the launcher's code shows
//    that). Wrong sizes -> false, ranges unchanged.
// c. Real data, frame 0 of the drive with all of its object boxes and
//    objectBoxMargin: GPU vs a CPU loop over insideObjectBox, bit for bit.
//    Needs production/data/<segment>/ with boxes.bin.
//
// Needs a GPU. From the repo root: ./tests/run_gpu.sh, or alone:
//   tools/nvcc.sh tests/test_drop_in_object_boxes_kernel.cu -o build/test_drop_in_object_boxes_kernel
//   ./build/test_drop_in_object_boxes_kernel

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "../production/generic/kernels.cuh"    // dropInObjectBoxesKernel
#include "../production/generic/launch.cuh"     // dropInObjectBoxesGPU, rangeToVehicleGPU, CHECK
#include "../production/adapters/waymo_frame.h" // loadWaymoSensor, loadWaymoFrame, loadWaymoPoses,
                                                // loadWaymoObjectBoxes

const char* realFolder = "production/data/10023947602400723454_1120_000_1140_000";

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

// A box whose axes are R's columns in the vehicle frame, centred at c.
ObjectBox makeBox(int object, const float R[3][3], float cx, float cy, float cz,
                  float halfX, float halfY, float halfZ) {
  Transform boxToVehicle;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) boxToVehicle.R[i][j] = R[i][j];
  boxToVehicle.t[0] = cx;
  boxToVehicle.t[1] = cy;
  boxToVehicle.t[2] = cz;
  ObjectBox box;
  box.object = object;
  invertTransform(boxToVehicle, box.vehicleToBox);
  box.halfSize[0] = halfX;
  box.halfSize[1] = halfY;
  box.halfSize[2] = halfZ;
  return box;
}

// Run the kernel straight (no launcher) on ranges + one guard slot.
std::vector<float> runKernel(const std::vector<Point>& pts, const std::vector<float>& ranges,
                             const std::vector<ObjectBox>& boxes, float margin, float guard) {
  const int N = static_cast<int>(pts.size());
  const int B = static_cast<int>(boxes.size());
  Point* d_pts;
  float* d_ranges;
  ObjectBox* d_boxes;
  CHECK(cudaMalloc(&d_pts, N * sizeof(Point)));
  CHECK(cudaMalloc(&d_ranges, (N + 1) * sizeof(float)));   // + 1: the guard slot
  CHECK(cudaMalloc(&d_boxes, B * sizeof(ObjectBox)));
  std::vector<float> withGuard = ranges;
  withGuard.push_back(guard);
  CHECK(cudaMemcpy(d_pts, pts.data(), N * sizeof(Point), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_ranges, withGuard.data(), (N + 1) * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_boxes, boxes.data(), B * sizeof(ObjectBox), cudaMemcpyHostToDevice));
  dropInObjectBoxesKernel<<<1, 256>>>(d_pts, d_ranges, N, d_boxes, B, margin);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaMemcpy(withGuard.data(), d_ranges, (N + 1) * sizeof(float), cudaMemcpyDeviceToHost));
  cudaFree(d_pts);
  cudaFree(d_ranges);
  cudaFree(d_boxes);
  return withGuard;
}

int main() {
  char name[240];
  const float straight[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  const float turned[3][3] = {{0, 0, 1}, {0, 1, 0}, {-1, 0, 0}};   // object forward = vehicle +x

  // A: 2 x 1.5 x 4 m at (0, 0, 10): x -1..1, y -0.75..0.75, z 8..12.
  // B: 2 x 2 x 4 m at (5, 0, 5), turned: x 3..7 (its length), y -1..1, z 4..6.
  const std::vector<ObjectBox> boxes = {makeBox(0, straight, 0, 0, 10, 1.0f, 0.75f, 2.0f),
                                        makeBox(1, turned, 5, 0, 5, 1.0f, 1.0f, 2.0f)};
  //                                         range   dot                 margin 0   margin 0.2
  const std::vector<float> ranges = {10.0f,  // 0  (0, 0, 10)       A centre   drop       drop
                                     12.1f,  // 1  (0, 0, 12.1)     past A +z  keep       drop
                                     13.0f,  // 2  (0, 0, 13)       far past   keep       keep
                                     8.4f,   // 3  (6.9, 0, 5)      in B       drop       drop
                                     8.1f,   // 4  (5, 0, 6.5)      past B +z  keep       keep
                                     -1.0f,  // 5  (0, 0, 10)       no return  stays -1   stays -1
                                     0.0f,   // 6  (0, 0, 0)        no return  stays 0    stays 0
                                     9.0f,   // 7  (0.5, -0.5, 9)   in A       drop       drop
                                     100.0f, // 8  (100, 0, 0)      far        keep       keep
                                     12.06f, // 9  (1, 0.75, 12)    A corner   drop       drop
                                     7.2f,   // 10 (7.1, 0, 5)      past B +x  keep       drop
                                     3.0f};  // 11 (0, 0, 3)        before A   keep       keep
  const std::vector<Point> pts = {{0, 0, 10},   {0, 0, 12.1f}, {0, 0, 13},  {6.9f, 0, 5},
                                  {5, 0, 6.5f}, {0, 0, 10},    {0, 0, 0},   {0.5f, -0.5f, 9},
                                  {100, 0, 0},  {1, 0.75f, 12}, {7.1f, 0, 5}, {0, 0, 3}};
  const int N = static_cast<int>(pts.size());
  const bool dropAt0[] = {true, false, false, true, false, false, false, true, false, true, false, false};
  const bool dropAt2[] = {true, true, false, true, false, false, false, true, false, true, true, false};
  const float guard = 12345.0f;

  // ---- a. the kernel, margins 0 and 0.2 ----
  for (int pass = 0; pass < 2; pass++) {
    const float margin = pass == 0 ? 0.0f : 0.2f;
    const bool* drop = pass == 0 ? dropAt0 : dropAt2;
    const std::vector<float> out = runKernel(pts, ranges, boxes, margin, guard);
    int wrong = 0;
    for (int i = 0; i < N; i++) {
      const float expected = drop[i] ? rangeMinReturn : ranges[i];
      if (out[i] != expected) {
        wrong++;
        printf("      margin %.1f, dot %d: range %g, expected %g\n", margin, i, out[i], expected);
      }
    }
    snprintf(name, sizeof name, "a%d. margin %.1f: all 12 ranges as written out (%d wrong)", pass + 1, margin, wrong);
    report(name, wrong == 0);
    snprintf(name, sizeof name, "a%d. margin %.1f: the guard slot past the end still holds 12345", pass + 3, margin);
    report(name, out[N] == guard);
  }

  // ---- b. the launcher ----
  {
    std::vector<float> r = ranges;
    fflush(stdout);
    const bool ok = dropInObjectBoxesGPU(pts, std::vector<ObjectBox>(), objectBoxMargin, r);
    fflush(stderr);
    report("b1. zero object boxes: returns true", ok);
    report("b2. zero object boxes: ranges unchanged bit for bit", memcmp(r.data(), ranges.data(), N * sizeof(float)) == 0 && r.size() == ranges.size());
  }
  {
    std::vector<float> r = ranges;
    const bool ok = dropInObjectBoxesGPU(pts, boxes, 0.2f, r);
    int wrong = 0;
    for (int i = 0; i < N; i++) wrong += r[i] != (dropAt2[i] ? rangeMinReturn : ranges[i]);
    snprintf(name, sizeof name, "b3. two boxes, margin 0.2: true, same ranges as a2 (%d wrong)", wrong);
    report(name, ok && wrong == 0 && r.size() == ranges.size());
  }
  {
    std::vector<float> r(ranges.begin(), ranges.end() - 1);   // 11 ranges for 12 dots
    const std::vector<float> before = r;
    fflush(stdout);
    const bool ok = dropInObjectBoxesGPU(pts, boxes, 0.2f, r);
    fflush(stderr);
    report("b4. 11 ranges for 12 dots: false, ranges unchanged", !ok && r == before);
  }
  {
    std::vector<float> r(ranges.begin(), ranges.end() - 1);
    const std::vector<float> before = r;
    fflush(stdout);
    const bool ok = dropInObjectBoxesGPU(pts, std::vector<ObjectBox>(), 0.2f, r);
    fflush(stderr);
    report("b5. 11 ranges for 12 dots, zero object boxes: still false (sizes come first)", !ok && r == before);
  }
  {
    std::vector<float> r;
    fflush(stdout);
    const bool ok = dropInObjectBoxesGPU(std::vector<Point>(), boxes, 0.2f, r);
    fflush(stderr);
    report("b6. no dots: false", !ok && r.empty());
  }

  // ---- c. real frame 0, all of its object boxes, objectBoxMargin ----
  {
    SensorModel sensor;
    RangeFrame frame;
    std::vector<WaymoPose> poses;
    std::vector<std::vector<ObjectBox>> boxesOfFrame;
    std::vector<std::string> objectIds;
    std::vector<Point> vehiclePoints;
    const bool loaded = loadWaymoSensor(realFolder, 1, sensor) && loadWaymoFrame(realFolder, 0, 1, frame) &&
                        loadWaymoPoses(realFolder, poses) &&
                        loadWaymoObjectBoxes(realFolder, static_cast<int>(poses.size()), boxesOfFrame, objectIds) &&
                        rangeToVehicleGPU(sensor, frame, vehiclePoints);
    report("c1. real frame 0 and its object boxes load", loaded);
    if (loaded) {
      const std::vector<ObjectBox>& frameBoxes = boxesOfFrame[0];
      std::vector<float> gpu = frame.ranges;
      const bool ok = dropInObjectBoxesGPU(vehiclePoints, frameBoxes, objectBoxMargin, gpu);

      // The CPU: the same rule, one dot at a time.
      std::vector<float> cpu = frame.ranges;
      for (size_t i = 0; i < cpu.size(); i++) {
        if (!(cpu[i] > rangeMinReturn)) continue;
        for (const ObjectBox& b : frameBoxes)
          if (insideObjectBox(vehiclePoints[i].x, vehiclePoints[i].y, vehiclePoints[i].z, b, objectBoxMargin)) {
            cpu[i] = rangeMinReturn;
            break;
          }
      }
      int differ = 0, dropped = 0, returnsBefore = 0;
      for (size_t i = 0; i < gpu.size(); i++) {
        differ += memcmp(&gpu[i], &cpu[i], sizeof(float)) != 0;
        returnsBefore += frame.ranges[i] > rangeMinReturn;
        dropped += frame.ranges[i] > rangeMinReturn && !(gpu[i] > rangeMinReturn);
      }
      printf("      frame 0: %zu object boxes, %d returns, %d dropped by the GPU\n",
             frameBoxes.size(), returnsBefore, dropped);
      printf("      GPU vs CPU: %d of %zu differ\n", differ, gpu.size());
      report("c2. launcher returns true", ok);
      report("c3. GPU vs CPU: 0 differ, bit for bit", ok && differ == 0);
      report("c4. some dots are dropped (frame 0 has labelled objects with points)", dropped > 0);
      report("c5. ranges keep their length (169600)", gpu.size() == frame.ranges.size());
    }
  }

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
