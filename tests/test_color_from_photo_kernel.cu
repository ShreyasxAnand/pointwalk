// GPU test: colorFromPhotoKernel (production/generic/kernels.cuh) and its
// launcher colorFromPhotosGPU (production/generic/launch.cuh).
//
// a. The kernel on 12 hand-placed dots and a 4 x 3 photo whose pixels all
//    differ. Camera fx = fy = 1, cx = 2, cy = 1.5, vehicle = camera frame, and
//    every dot that should land is at z = 1, so u = x + 2 and v = y + 1.5
//    exactly. Includes the traps: u = -0.5 (an int cast gives 0, floor gives
//    -1), u = width, v = height, a dot behind the camera whose x/z lands
//    inside, a dot nearer than cameraMinDepth, a dot with no return. colors
//    has one guard slot past the end.
// b. The launcher, two cameras in a row: the second wins where both see a dot;
//    where only the first sees it, the first's colour stays. Zero cameras ->
//    true, colors unchanged. Wrong sizes -> false, colors unchanged.
// c. Real frame 150 (the car is still), all five cameras in loadWaymoCameras'
//    order: GPU vs a CPU loop over cameraToPixel, bit for bit.
//    Needs production/data/<segment>/ with camera_calibration.bin and camera/.
//
// Needs a GPU. From the repo root: ./tests/run_gpu.sh, or alone:
//   tools/nvcc.sh tests/test_color_from_photo_kernel.cu -o build/test_color_from_photo_kernel
//   ./build/test_color_from_photo_kernel

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "../production/generic/kernels.cuh"    // colorFromPhotoKernel
#include "../production/generic/launch.cuh"     // colorFromPhotosGPU, rangeToVehicleGPU, CHECK
#include "../production/generic/photo.h"        // Photo
#include "../production/adapters/waymo_frame.h" // loadWaymoSensor, loadWaymoFrame, loadWaymoCameras, loadWaymoPhoto

const char* realFolder = "production/data/10023947602400723454_1120_000_1140_000";
const int realFrame = 150;

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

bool same(const Color& a, const Color& b) { return a.r == b.r && a.g == b.g && a.b == b.b; }

// Pixel (col, row) of the test photo: every pixel a different colour.
Color pixelColor(int col, int row) {
  return Color{static_cast<unsigned char>(10 + 60 * col), static_cast<unsigned char>(20 + 80 * row), 7};
}

// Run the kernel straight (no launcher) on colors + one guard slot.
std::vector<Color> runKernel(const std::vector<Point>& pts, const std::vector<float>& ranges,
                             const CameraModel& camera, const Photo& photo,
                             const std::vector<Color>& colors, Color guard) {
  const int N = static_cast<int>(pts.size());
  const size_t numPixels = photo.pixels.size();
  Point* d_pts;
  float* d_ranges;
  Color* d_pixels;
  Color* d_colors;
  CHECK(cudaMalloc(&d_pts, N * sizeof(Point)));
  CHECK(cudaMalloc(&d_ranges, N * sizeof(float)));
  CHECK(cudaMalloc(&d_pixels, numPixels * sizeof(Color)));
  CHECK(cudaMalloc(&d_colors, (N + 1) * sizeof(Color)));   // + 1: the guard slot
  std::vector<Color> withGuard = colors;
  withGuard.push_back(guard);
  CHECK(cudaMemcpy(d_pts, pts.data(), N * sizeof(Point), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_ranges, ranges.data(), N * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_pixels, photo.pixels.data(), numPixels * sizeof(Color), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_colors, withGuard.data(), (N + 1) * sizeof(Color), cudaMemcpyHostToDevice));
  colorFromPhotoKernel<<<1, 256>>>(d_pts, d_ranges, N, camera, d_pixels, d_colors);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaMemcpy(withGuard.data(), d_colors, (N + 1) * sizeof(Color), cudaMemcpyDeviceToHost));
  cudaFree(d_pts);
  cudaFree(d_ranges);
  cudaFree(d_pixels);
  cudaFree(d_colors);
  return withGuard;
}

int main() {
  char name[240];
  const Transform identity{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {0, 0, 0}};
  const CameraModel camA{4, 3, 1.0f, 1.0f, 2.0f, 1.5f, identity};
  // Camera B: the same, but a dot is 1 m further right in its frame: u = x + 3.
  const CameraModel camB{4, 3, 1.0f, 1.0f, 2.0f, 1.5f, Transform{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {1, 0, 0}}};
  Photo photo{4, 3, {}};
  for (int row = 0; row < 3; row++)
    for (int col = 0; col < 4; col++) photo.pixels.push_back(pixelColor(col, row));
  Photo photoB{4, 3, std::vector<Color>(12, Color{1, 2, 3})};   // one colour everywhere

  const Color grey{100, 100, 100};
  //                                         dot                  u, v            expected (camera A)
  const std::vector<Point> pts = {{0, 0, 1},          // 0        2, 1.5          pixel (2, 1)
                                  {-1, 0, 1},         // 1        1.0, 1.5        pixel (1, 1): u exactly 1 -> column 1
                                  {-2.5f, 0, 1},      // 2        -0.5, 1.5       outside (floor -1; an int cast says 0)
                                  {2, 0, 1},          // 3        4.0, 1.5        outside (u = width)
                                  {1.75f, 1.25f, 1},  // 4        3.75, 2.75      pixel (3, 2), the last pixel
                                  {0, -1.5f, 1},      // 5        2, 0            pixel (2, 0)
                                  {0, 1.5f, 1},       // 6        2, 3.0          outside (v = height)
                                  {1, 0.5f, -1},      // 7        behind; x/z gives (1, 1): must stay grey
                                  {0, 0, 1},          // 8        no return       stays grey
                                  {0, 0, 0.05f},      // 9        nearer than cameraMinDepth: stays grey
                                  {-1.5f, -1, 1},     // 10       0.5, 0.5        pixel (0, 0)
                                  {-2, -1.5f, 1}};    // 11       0, 0            pixel (0, 0), exactly on the corner
  const std::vector<float> ranges = {1, 1, 2.7f, 2.2f, 2.4f, 1.8f, 1.8f, 1.6f, -1, 0.05f, 2.0f, 2.7f};
  const int N = static_cast<int>(pts.size());
  // -1: stays grey; otherwise col * 10 + row of the expected pixel.
  const int expectedA[] = {21, 11, -1, -1, 32, 20, -1, -1, -1, -1, 0, 0};
  const std::vector<Color> greys(N, grey);
  const Color guard{9, 9, 9};

  // ---- a. the kernel, camera A ----
  {
    const std::vector<Color> out = runKernel(pts, ranges, camA, photo, greys, guard);
    int wrong = 0;
    for (int i = 0; i < N; i++) {
      const Color want = expectedA[i] < 0 ? grey : pixelColor(expectedA[i] / 10, expectedA[i] % 10);
      if (!same(out[i], want)) {
        wrong++;
        printf("      dot %d: colour (%d, %d, %d), expected (%d, %d, %d)\n", i, out[i].r, out[i].g, out[i].b,
               want.r, want.g, want.b);
      }
    }
    snprintf(name, sizeof name, "a1. all 12 colours as written out (%d wrong)", wrong);
    report(name, wrong == 0);
    report("a2. the guard slot past the end still holds (9, 9, 9)", same(out[N], guard));
  }

  // ---- b. the launcher ----
  {
    // Camera A then B: B sees (u = x + 3) dots 0, 1, 2, 5, 10, 11 (u 3, 2, 0.5, 3, 1.5, 1);
    // dot 2 is outside A but inside B; dot 4 (u 4.75) is inside A only.
    std::vector<Color> c = greys;
    const bool ok = colorFromPhotosGPU(pts, ranges, {camA, camB}, {photo, photoB}, c);
    const Color b{1, 2, 3};
    const bool order = same(c[0], b) && same(c[1], b) && same(c[2], b) && same(c[5], b) &&
                       same(c[10], b) && same(c[11], b);
    report("b1. two cameras: true", ok);
    report("b2. dots 0, 1, 2, 5, 10, 11 (seen by B, the later camera) have B's colour", ok && order);
    report("b3. dot 4 (seen by A only) keeps A's colour, pixel (3, 2)", ok && same(c[4], pixelColor(3, 2)));
    report("b4. dots 3, 6, 7, 8, 9 (seen by neither) stay grey",
           ok && same(c[3], grey) && same(c[6], grey) && same(c[7], grey) && same(c[8], grey) && same(c[9], grey));
  }
  {
    std::vector<Color> c = greys;
    fflush(stdout);
    const bool ok = colorFromPhotosGPU(pts, ranges, {}, {}, c);
    fflush(stderr);
    bool unchanged = c.size() == greys.size();
    for (size_t i = 0; unchanged && i < c.size(); i++) unchanged = same(c[i], greys[i]);
    report("b5. zero cameras: true, colors unchanged", ok && unchanged);
  }
  struct Refused { const char* what; std::vector<Point> p; std::vector<float> r; std::vector<CameraModel> cams;
                   std::vector<Photo> photos; std::vector<Color> c; };
  Photo wrongSize{3, 3, std::vector<Color>(9, grey)};            // camera says 4 x 3
  Photo shortPixels{4, 3, std::vector<Color>(11, grey)};         // 11 pixels for 4 x 3
  std::vector<float> shortRanges(ranges.begin(), ranges.end() - 1);
  std::vector<Color> shortColors(greys.begin(), greys.end() - 1);
  Refused refused[] = {
    {"b6. photo 3 x 3 for a 4 x 3 camera: false", pts, ranges, {camA}, {wrongSize}, greys},
    {"b7. 11 pixels for a 4 x 3 photo: false", pts, ranges, {camA}, {shortPixels}, greys},
    {"b8. 2 cameras, 1 photo: false", pts, ranges, {camA, camB}, {photo}, greys},
    {"b9. 11 ranges for 12 dots: false", pts, shortRanges, {camA}, {photo}, greys},
    {"b10. 11 colours for 12 dots: false", pts, ranges, {camA}, {photo}, shortColors},
    {"b11. 11 ranges for 12 dots, zero cameras: still false (sizes come first)", pts, shortRanges, {}, {}, greys},
    {"b12. no dots: false", {}, {}, {camA}, {photo}, {}},
  };
  for (Refused& t : refused) {
    const std::vector<Color> before = t.c;
    fflush(stdout);
    const bool ok = colorFromPhotosGPU(t.p, t.r, t.cams, t.photos, t.c);
    fflush(stderr);
    bool unchanged = t.c.size() == before.size();
    for (size_t i = 0; unchanged && i < before.size(); i++) unchanged = same(t.c[i], before[i]);
    snprintf(name, sizeof name, "%s, colors unchanged", t.what);
    report(name, !ok && unchanged);
  }

  // ---- c. real frame 150, all five cameras ----
  {
    SensorModel sensor;
    RangeFrame frame;
    std::vector<CameraModel> cameras;
    std::vector<int> cameraNames;
    std::vector<Point> vehiclePoints;
    bool loaded = loadWaymoSensor(realFolder, 1, sensor) && loadWaymoFrame(realFolder, realFrame, 1, frame) &&
                  loadWaymoCameras(realFolder, cameras, cameraNames) &&
                  rangeToVehicleGPU(sensor, frame, vehiclePoints);
    std::vector<Photo> photos(cameras.size());
    for (size_t k = 0; loaded && k < cameras.size(); k++)
      loaded = loadWaymoPhoto(realFolder, realFrame, cameraNames[k], photos[k]);
    report("c1. real frame 150, its five cameras and photos load", loaded && cameras.size() == 5);
    if (loaded) {
      std::vector<Color> gpu = frame.colors;
      const bool ok = colorFromPhotosGPU(vehiclePoints, frame.ranges, cameras, photos, gpu);

      // The CPU: the same rule, one dot at a time, cameras in the same order.
      std::vector<Color> cpu = frame.colors;
      for (size_t k = 0; k < cameras.size(); k++) {
        const CameraModel& cam = cameras[k];
        for (size_t i = 0; i < cpu.size(); i++) {
          if (!(frame.ranges[i] > rangeMinReturn)) continue;
          float x, y, z, u, v;
          applyTransform(vehiclePoints[i].x, vehiclePoints[i].y, vehiclePoints[i].z, cam.vehicleToCamera, x, y, z);
          if (!cameraToPixel(x, y, z, cam, u, v)) continue;
          const float col = floorf(u), row = floorf(v);
          if (col < 0 || row < 0 || col >= cam.width || row >= cam.height) continue;
          cpu[i] = photos[k].pixels[static_cast<size_t>(row) * cam.width + static_cast<size_t>(col)];
        }
      }
      int differ = 0, changed = 0;
      for (size_t i = 0; i < gpu.size(); i++) {
        differ += !same(gpu[i], cpu[i]);
        changed += !same(gpu[i], frame.colors[i]);
      }
      printf("      frame %d: cameras in order", realFrame);
      for (int n : cameraNames) printf(" %d", n);
      printf("; %d of %zu dots changed colour on the GPU\n", changed, gpu.size());
      printf("      GPU vs CPU: %d of %zu differ\n", differ, gpu.size());
      report("c2. launcher returns true", ok);
      report("c3. GPU vs CPU: 0 differ, bit for bit", ok && differ == 0);
      report("c4. some dots changed colour (five cameras see most of the front half)", changed > 0);
      report("c5. the front camera (Waymo 1) runs last", !cameraNames.empty() && cameraNames.back() == 1);
    }
  }

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
