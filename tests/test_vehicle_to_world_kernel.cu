// GPU test: vehicleToWorldKernel (production/generic/kernels.cuh) on a dirty buffer.
// The output buffer is filled with 0xFF bytes first, as a reused buffer would
// be, and has one extra slot past the end that the kernel must not touch.
// Every box gets its own transform, so reading the wrong box's transform shows.
// Empty boxes (decided by range) must be (0, 0, 0) even when their vehicle dot
// is not; a real box whose vehicle dot is (0, 0, 0) must come out as its t.
// The others must equal the CPU (applyTransform) bit for bit.
//
// Needs a GPU. From the repo root: ./tests/run_gpu.sh, or alone:
//   tools/nvcc.sh tests/test_vehicle_to_world_kernel.cu -o build/test_vehicle_to_world_kernel
//   ./build/test_vehicle_to_world_kernel

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include "../production/generic/kernels.cuh"   // vehicleToWorldKernel
#include "../production/generic/launch.cuh"    // CHECK

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

// A turn of `degrees` to the right about the y axis (y down), then a shift.
Transform turnAndShift(float degrees, float tx, float ty, float tz) {
  const float a = degrees * 3.14159265f / 180.0f;
  const float c = cosf(a), s = sinf(a);
  return Transform{{{c, 0, s}, {0, 1, 0}, {-s, 0, c}}, {tx, ty, tz}};
}

int main() {
  const int N = 8;
  // Box 2: range -1, box 5: range 0 -> empty. Their dots are not (0, 0, 0)
  // on purpose: the range decides, not the dot.
  // Box 4: a real return whose vehicle dot is exactly (0, 0, 0).
  const std::vector<float> ranges = {10.0f, 4.0f, -1.0f, 7.5f, 2.0f, 0.0f, 30.0f, 12.0f};
  const std::vector<Point> vehiclePoints = {
      {2.0f, 1.5f, 10.0f},  {-1.0f, 0.5f, 3.0f}, {7.0f, 7.0f, 7.0f},   {0.25f, -2.0f, 6.0f},
      {0.0f, 0.0f, 0.0f},   {3.0f, 3.0f, 3.0f},  {-12.0f, 1.0f, 25.0f}, {5.5f, 0.75f, -9.0f}};
  std::vector<Transform> vehicleToWorld(N);
  vehicleToWorld[0] = turnAndShift(30.0f, 12.5f, 0.0f, 40.0f);   // the worked example from the spec
  for (int box = 1; box < N; box++)
    vehicleToWorld[box] = turnAndShift(10.0f * box, 1.0f * box, -0.5f * box, 100.0f + box);

  float* d_ranges;
  Point* d_vehiclePoints;
  Transform* d_vehicleToWorld;
  Point* d_worldPoints;
  CHECK(cudaMalloc(&d_ranges, N * sizeof(float)));
  CHECK(cudaMalloc(&d_vehiclePoints, N * sizeof(Point)));
  CHECK(cudaMalloc(&d_vehicleToWorld, N * sizeof(Transform)));
  CHECK(cudaMalloc(&d_worldPoints, (N + 1) * sizeof(Point)));   // + 1: a guard slot past the end
  CHECK(cudaMemcpy(d_ranges, ranges.data(), N * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_vehiclePoints, vehiclePoints.data(), N * sizeof(Point), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_vehicleToWorld, vehicleToWorld.data(), N * sizeof(Transform), cudaMemcpyHostToDevice));
  CHECK(cudaMemset(d_worldPoints, 0xFF, (N + 1) * sizeof(Point)));   // garbage, as a reused buffer would hold

  vehicleToWorldKernel<<<1, 256>>>(d_vehiclePoints, d_ranges, d_vehicleToWorld, N, d_worldPoints);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());

  std::vector<Point> w(N + 1);
  CHECK(cudaMemcpy(w.data(), d_worldPoints, (N + 1) * sizeof(Point), cudaMemcpyDeviceToHost));
  cudaFree(d_ranges);
  cudaFree(d_vehiclePoints);
  cudaFree(d_vehicleToWorld);
  cudaFree(d_worldPoints);

  char name[200];
  int check = 1, differ = 0;
  for (int box = 0; box < N; box++) {
    printf("      box %d range %5.1f, vehicle (%g, %g, %g) -> world (%.6f, %.6f, %.6f)\n", box, ranges[box],
           vehiclePoints[box].x, vehiclePoints[box].y, vehiclePoints[box].z, w[box].x, w[box].y, w[box].z);
    float x, y, z;   // the same box on the CPU
    if (ranges[box] <= rangeMinReturn) {
      x = y = z = 0.0f;
    } else {
      const Point& v = vehiclePoints[box];
      applyTransform(v.x, v.y, v.z, vehicleToWorld[box], x, y, z);
    }
    const bool same = w[box].x == x && w[box].y == y && w[box].z == z;
    if (!same) differ++;
    snprintf(name, sizeof name, "%d. box %d equals the CPU bit for bit (CPU (%.6f, %.6f, %.6f))",
             check++, box, x, y, z);
    report(name, same);
  }
  printf("      GPU vs CPU: %d of %d differ\n", differ, N);

  report("9. box 2 (range -1, dot (7, 7, 7)) is empty: (0, 0, 0)",
         w[2].x == 0.0f && w[2].y == 0.0f && w[2].z == 0.0f);
  report("10. box 5 (range 0, dot (3, 3, 3)) is empty: (0, 0, 0)",
         w[5].x == 0.0f && w[5].y == 0.0f && w[5].z == 0.0f);
  const Transform& t4 = vehicleToWorld[4];
  report("11. box 4 (range 2, dot (0, 0, 0)) is a real return: comes out as its own t (4, -2, 104)",
         w[4].x == t4.t[0] && w[4].y == t4.t[1] && w[4].z == t4.t[2]);
  report("12. box 0 is the worked example: (19.232052, 1.5, 47.660255) within 1e-5 m",
         fabsf(w[0].x - 19.232052f) < 1e-5f && fabsf(w[0].y - 1.5f) < 1e-5f && fabsf(w[0].z - 47.660255f) < 1e-5f);
  Point untouched;
  memset(&untouched, 0xFF, sizeof untouched);
  report("13. the guard slot past the last box still holds the 0xFF bytes",
         memcmp(&w[N], &untouched, sizeof(Point)) == 0);

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
