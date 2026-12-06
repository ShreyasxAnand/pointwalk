// GPU test: objectBoxOfDotsKernel and objectBoxOfDotsGPU on hand-placed dots, then real frame 0
// vs a CPU loop over objectBoxOfDot, bit for bit. Needs a GPU and data/<segment>/ with boxes.bin.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "../generic/kernels.cuh"    // objectBoxOfDotsKernel
#include "../generic/launch.cuh"     // objectBoxOfDotsGPU, rangeToVehicleGPU, CHECK
#include "../adapters/waymo_frame.h" // loadWaymoSensor, loadWaymoFrame, loadWaymoPoses, loadWaymoObjectBoxes

const char* realFolder = "data/10023947602400723454_1120_000_1140_000";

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
  box.type = objectVehicle;
  invertTransform(boxToVehicle, box.vehicleToBox);
  box.halfSize[0] = halfX;
  box.halfSize[1] = halfY;
  box.halfSize[2] = halfZ;
  return box;
}

const int guardOwner = 12345;
const Point guardPoint = {9.0f, 9.0f, 9.0f};

// Run the kernel straight (no launcher). Both outputs start as the guard values and have one slot past the end.
void runKernel(const std::vector<Point>& pts, const std::vector<float>& ranges,
               const std::vector<ObjectBox>& boxes, float margin,
               std::vector<int>& owners, std::vector<Point>& boxPoints) {
  const int N = static_cast<int>(pts.size());
  const int B = static_cast<int>(boxes.size());
  Point* d_pts;
  float* d_ranges;
  ObjectBox* d_boxes;
  int* d_owners;
  Point* d_boxPoints;
  CHECK(cudaMalloc(&d_pts, N * sizeof(Point)));
  CHECK(cudaMalloc(&d_ranges, N * sizeof(float)));
  CHECK(cudaMalloc(&d_boxes, B * sizeof(ObjectBox)));
  CHECK(cudaMalloc(&d_owners, (N + 1) * sizeof(int)));
  CHECK(cudaMalloc(&d_boxPoints, (N + 1) * sizeof(Point)));
  owners.assign(N + 1, guardOwner);
  boxPoints.assign(N + 1, guardPoint);
  CHECK(cudaMemcpy(d_pts, pts.data(), N * sizeof(Point), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_ranges, ranges.data(), N * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_boxes, boxes.data(), B * sizeof(ObjectBox), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_owners, owners.data(), (N + 1) * sizeof(int), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_boxPoints, boxPoints.data(), (N + 1) * sizeof(Point), cudaMemcpyHostToDevice));
  objectBoxOfDotsKernel<<<1, 256>>>(d_pts, d_ranges, N, d_boxes, B, margin, d_owners, d_boxPoints);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaMemcpy(owners.data(), d_owners, (N + 1) * sizeof(int), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(boxPoints.data(), d_boxPoints, (N + 1) * sizeof(Point), cudaMemcpyDeviceToHost));
  cudaFree(d_pts);
  cudaFree(d_ranges);
  cudaFree(d_boxes);
  cudaFree(d_owners);
  cudaFree(d_boxPoints);
}

bool nearPoint(const Point& a, const Point& b) {
  return fabsf(a.x - b.x) < 1e-5f && fabsf(a.y - b.y) < 1e-5f && fabsf(a.z - b.z) < 1e-5f;
}

// How many of the first N dots have the wrong owner or box-frame dot; prints each.
int countWrong(const char* label, int N, const std::vector<int>& owners, const std::vector<Point>& boxPoints,
               const int* wantOwner, const Point* wantPoint) {
  int wrong = 0;
  for (int i = 0; i < N; i++) {
    const Point want = wantOwner[i] < 0 ? Point{0.0f, 0.0f, 0.0f} : wantPoint[i];
    if (owners[i] == wantOwner[i] && nearPoint(boxPoints[i], want)) continue;
    wrong++;
    printf("      %s, dot %d: owner %d, box-frame dot (%g, %g, %g); expected %d, (%g, %g, %g)\n", label, i,
           owners[i], boxPoints[i].x, boxPoints[i].y, boxPoints[i].z, wantOwner[i], want.x, want.y, want.z);
  }
  return wrong;
}

int main() {
  char name[240];
  const float straight[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  const float turned[3][3] = {{0, 0, 1}, {0, 1, 0}, {-1, 0, 0}};   // object forward = vehicle +x

  // Object 7 (A): 2 x 1.5 x 4 m at (0, 0, 10): x -1..1, y -0.75..0.75, z 8..12.
  // Object 3 (B): 2 x 2 x 4 m at (5, 0, 5), turned: x 3..7 (its length), y -1..1, z 4..6.
  const std::vector<ObjectBox> boxes = {makeBox(7, straight, 0, 0, 10, 1.0f, 0.75f, 2.0f),
                                        makeBox(3, turned, 5, 0, 5, 1.0f, 1.0f, 2.0f)};
  //                                         range   dot                 margin 0   margin 0.2
  const std::vector<float> ranges = {10.0f,  // 0  (0, 0, 10)       A centre   7          7
                                     12.1f,  // 1  (0, 0, 12.1)     past A +z  -1         7
                                     13.0f,  // 2  (0, 0, 13)       far past   -1         -1
                                     8.4f,   // 3  (6.9, 0, 5)      in B       3          3
                                     8.1f,   // 4  (5, 0, 6.5)      past B     -1         -1
                                     -1.0f,  // 5  (0, 0, 10)       no return  -1         -1
                                     0.0f,   // 6  (0, 0, 0)        no return  -1         -1
                                     9.0f,   // 7  (0.5, -0.5, 9)   in A       7          7
                                     100.0f, // 8  (100, 0, 0)      far        -1         -1
                                     12.06f, // 9  (1, 0.75, 12)    A corner   7          7
                                     7.2f,   // 10 (7.1, 0, 5)      past B     -1         3
                                     3.0f};  // 11 (0, 0, 3)        before A   -1         -1
  const std::vector<Point> pts = {{0, 0, 10},   {0, 0, 12.1f}, {0, 0, 13},  {6.9f, 0, 5},
                                  {5, 0, 6.5f}, {0, 0, 10},    {0, 0, 0},   {0.5f, -0.5f, 9},
                                  {100, 0, 0},  {1, 0.75f, 12}, {7.1f, 0, 5}, {0, 0, 3}};
  const int N = static_cast<int>(pts.size());
  const int ownerAt0[] = {7, -1, -1, 3, -1, -1, -1, 7, -1, 7, -1, -1};
  const int ownerAt2[] = {7, 7, -1, 3, -1, -1, -1, 7, -1, 7, 3, -1};
  // The dot in its owner's box frame (used only where there is an owner). B's z is vehicle x - 5.
  const Point boxPoint[] = {{0, 0, 0}, {0, 0, 2.1f}, {0, 0, 0}, {0, 0, 1.9f}, {0, 0, 0}, {0, 0, 0},
                            {0, 0, 0}, {0.5f, -0.5f, -1}, {0, 0, 0}, {1, 0.75f, 2}, {0, 0, 2.1f}, {0, 0, 0}};

  // ---- a. the kernel, margins 0 and 0.2 ----
  for (int pass = 0; pass < 2; pass++) {
    const float margin = pass == 0 ? 0.0f : 0.2f;
    const int* want = pass == 0 ? ownerAt0 : ownerAt2;
    std::vector<int> owners;
    std::vector<Point> boxPoints;
    runKernel(pts, ranges, boxes, margin, owners, boxPoints);
    snprintf(name, sizeof name, "margin %.1f", margin);
    const int wrong = countWrong(name, N, owners, boxPoints, want, boxPoint);
    snprintf(name, sizeof name, "a%d. margin %.1f: all 12 owners and box-frame dots as written out (%d wrong)",
             pass + 1, margin, wrong);
    report(name, wrong == 0);
    snprintf(name, sizeof name, "a%d. margin %.1f: the guard slots past the end are untouched", pass + 3, margin);
    report(name, owners[N] == guardOwner && memcmp(&boxPoints[N], &guardPoint, sizeof(Point)) == 0);
  }

  // ---- b. the launcher ----
  {
    std::vector<int> owners;
    std::vector<Point> boxPoints;
    const bool ok = objectBoxOfDotsGPU(pts, ranges, std::vector<ObjectBox>(), objectBoxMargin, owners, boxPoints);
    bool allNone = owners.size() == pts.size() && boxPoints.size() == pts.size();
    for (size_t i = 0; allNone && i < owners.size(); i++)
      allNone = owners[i] == -1 && nearPoint(boxPoints[i], Point{0.0f, 0.0f, 0.0f});
    report("b1. zero object boxes: true, every owner -1, every box-frame dot (0, 0, 0)", ok && allNone);
  }
  {
    std::vector<int> owners;
    std::vector<Point> boxPoints;
    const bool ok = objectBoxOfDotsGPU(pts, ranges, boxes, 0.2f, owners, boxPoints);
    const bool sized = owners.size() == pts.size() && boxPoints.size() == pts.size();
    const int wrong = sized ? countWrong("launcher", N, owners, boxPoints, ownerAt2, boxPoint) : N;
    snprintf(name, sizeof name, "b2. two boxes, margin 0.2: true, same answers as a2 (%d wrong)", wrong);
    report(name, ok && sized && wrong == 0);
  }
  {
    const std::vector<float> short11(ranges.begin(), ranges.end() - 1);   // 11 ranges for 12 dots
    std::vector<int> owners = {42};
    std::vector<Point> boxPoints;
    fflush(stdout);
    const bool ok = objectBoxOfDotsGPU(pts, short11, boxes, 0.2f, owners, boxPoints);
    fflush(stderr);
    report("b3. 11 ranges for 12 dots: false, outputs unchanged",
           !ok && owners.size() == 1 && owners[0] == 42 && boxPoints.empty());
  }
  {
    std::vector<int> owners;
    std::vector<Point> boxPoints;
    fflush(stdout);
    const bool ok = objectBoxOfDotsGPU(std::vector<Point>(), std::vector<float>(), boxes, 0.2f, owners, boxPoints);
    fflush(stderr);
    report("b4. no dots: false", !ok && owners.empty());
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
      std::vector<int> gpuOwners;
      std::vector<Point> gpuPoints;
      const bool ok = objectBoxOfDotsGPU(vehiclePoints, frame.ranges, frameBoxes, objectBoxMargin, gpuOwners, gpuPoints);
      const size_t numDots = vehiclePoints.size();
      const bool sized = gpuOwners.size() == numDots && gpuPoints.size() == numDots;

      // The CPU: the same rule, one dot at a time.
      std::vector<int> cpuOwners(numDots, -1);
      std::vector<Point> cpuPoints(numDots, Point{0.0f, 0.0f, 0.0f});
      for (size_t i = 0; i < numDots; i++) {
        if (!(frame.ranges[i] > rangeMinReturn)) continue;
        float xb, yb, zb;
        const int b = objectBoxOfDot(vehiclePoints[i].x, vehiclePoints[i].y, vehiclePoints[i].z, frameBoxes.data(),
                                     static_cast<int>(frameBoxes.size()), objectBoxMargin, xb, yb, zb);
        if (b < 0) continue;
        cpuOwners[i] = frameBoxes[b].object;
        cpuPoints[i] = Point{xb, yb, zb};
      }
      int differ = 0, owned = 0, returns = 0;
      for (size_t i = 0; sized && i < numDots; i++) {
        differ += gpuOwners[i] != cpuOwners[i] || memcmp(&gpuPoints[i], &cpuPoints[i], sizeof(Point)) != 0;
        returns += frame.ranges[i] > rangeMinReturn;
        owned += cpuOwners[i] >= 0;
      }
      printf("      frame 0: %zu object boxes, %d returns, %d owned by an object (CPU)\n",
             frameBoxes.size(), returns, owned);
      printf("      GPU vs CPU: %d of %zu differ\n", differ, numDots);
      report("c2. launcher returns true, outputs have one entry per dot (169600)", ok && sized && numDots == 169600);
      report("c3. GPU vs CPU: 0 differ, bit for bit", ok && sized && differ == 0);
      report("c4. some dots are owned (frame 0 has labelled objects with points)", owned > 0);
    }
  }

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
