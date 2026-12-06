// GPU test: colorKernel + resolveKernel vs the same passes on the CPU, bit for bit:
// hand cases, then 1,000,000 dots from three poses.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include "../generic/kernels.cuh"   // colorKernel, resolveKernel
#include "../generic/launch.cuh"    // CHECK

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

const int W = 640, H = 480;
const Packed emptyNote = packDepthIndex(1e30f, 0);   // "really far": no dot here

// The viewer's lens, placed by setPose.
CameraModel viewerCamera(float x, float y, float z, float yaw, float pitch) {
  CameraModel cam;
  cam.width = W;
  cam.height = H;
  cam.fx = 500.0f;
  cam.fy = 500.0f;
  cam.cx = 320.0f;
  cam.cy = 240.0f;
  setPose(cam.toCamera, x, y, z, yaw, pitch);
  return cam;
}

// CPU version of colorKernel: every dot, the nearest per pixel wins.
std::vector<Packed> notesCPU(const std::vector<Point>& pts, const CameraModel& cam) {
  std::vector<Packed> notes(W * H, emptyNote);
  for (size_t i = 0; i < pts.size(); i++) {
    float xc, yc, zc, u, v;
    applyTransform(pts[i].x, pts[i].y, pts[i].z, cam.toCamera, xc, yc, zc);
    if (!cameraToPixel(xc, yc, zc, cam, u, v) || zc < viewerNearDepth) continue;
    const int px = (int)floorf(u), py = (int)floorf(v);
    if (px < 0 || px >= cam.width || py < 0 || py >= cam.height) continue;
    const Packed glued = packDepthIndex(zc, (unsigned int)i);
    Packed& note = notes[py * cam.width + px];
    if (glued < note) note = glued;
  }
  return notes;
}

// CPU version of resolveKernel.
std::vector<Color> pictureCPU(const std::vector<Packed>& notes, const std::vector<Color>& colors) {
  std::vector<Color> image(notes.size());
  for (size_t k = 0; k < notes.size(); k++)
    image[k] = unpackDepth(notes[k]) >= 1e29f ? Color{0, 0, 0} : colors[unpackIndex(notes[k])];
  return image;
}

// Both passes on the GPU.
void drawGPU(const std::vector<Point>& pts, const std::vector<Color>& colors, const CameraModel& cam,
             std::vector<Packed>& notes, std::vector<Color>& image) {
  const int N = (int)pts.size();
  Point* d_pts;
  Color* d_colors;
  Packed* d_notes;
  Color* d_image;
  CHECK(cudaMalloc(&d_pts, N * sizeof(Point)));
  CHECK(cudaMalloc(&d_colors, N * sizeof(Color)));
  CHECK(cudaMalloc(&d_notes, W * H * sizeof(Packed)));
  CHECK(cudaMalloc(&d_image, W * H * sizeof(Color)));
  CHECK(cudaMemcpy(d_pts, pts.data(), N * sizeof(Point), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_colors, colors.data(), N * sizeof(Color), cudaMemcpyHostToDevice));
  notes.assign(W * H, emptyNote);
  CHECK(cudaMemcpy(d_notes, notes.data(), W * H * sizeof(Packed), cudaMemcpyHostToDevice));
  CHECK(cudaMemset(d_image, 0x7F, W * H * sizeof(Color)));   // garbage: every pixel must be written
  const int threads = 256;
  colorKernel<<<(N + threads - 1) / threads, threads>>>(d_pts, N, cam, d_notes);
  resolveKernel<<<(W * H + threads - 1) / threads, threads>>>(d_notes, d_colors, W * H, d_image);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  image.resize(W * H);
  CHECK(cudaMemcpy(notes.data(), d_notes, W * H * sizeof(Packed), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(image.data(), d_image, W * H * sizeof(Color), cudaMemcpyDeviceToHost));
  cudaFree(d_pts);
  cudaFree(d_colors);
  cudaFree(d_notes);
  cudaFree(d_image);
}

int countNotes(const std::vector<Packed>& notes) {
  int n = 0;
  for (Packed note : notes) n += note != emptyNote;
  return n;
}

// Draw a few dots on the GPU with the camera at the origin, facing +z.
std::vector<Packed> handNotes(const std::vector<Point>& pts) {
  std::vector<Color> colors(pts.size(), Color{200, 100, 50});
  std::vector<Packed> notes;
  std::vector<Color> image;
  drawGPU(pts, colors, viewerCamera(0, 0, 0, 0, 0), notes, image);
  return notes;
}

int main() {
  const int centre = 240 * W + 320;   // pixel (320, 240): straight ahead

  // ---- a. Hand cases ----
  {
    std::vector<Packed> n = handNotes({{0.0f, 0.0f, 5.0f}});
    report("a1. dot 5 m ahead: centre pixel holds (5 m, dot 0)", n[centre] == packDepthIndex(5.0f, 0));
    report("a1. and no other pixel has a note", countNotes(n) == 1);
  }
  {
    // Dot 0 at 5 m, dot 1 at exactly 0.1 m on the same pixel: dot 1 would win if drawn.
    std::vector<Packed> n = handNotes({{0.0f, 0.0f, 5.0f}, {0.0f, 0.0f, cameraMinDepth}});
    report("a2. dot at exactly cameraMinDepth is not drawn: centre keeps dot 0", n[centre] == packDepthIndex(5.0f, 0));
  }
  {
    // Dot 1 at 0.5 m, nearer than viewerNearDepth (1 m), on the same pixel as dot 0 at 5 m.
    std::vector<Packed> n = handNotes({{0.0f, 0.0f, 5.0f}, {0.0f, 0.0f, 0.5f}, {0.0f, 0.0f, viewerNearDepth}});
    report("a6. dot at 0.5 m (nearer than viewerNearDepth) not drawn; dot at exactly 1 m drawn",
           n[centre] == packDepthIndex(viewerNearDepth, 2));
  }
  {
    std::vector<Packed> n = handNotes({{0.0f, 0.0f, -5.0f}, {10.0f, 0.0f, 1.0f}, {0.0f, -9.0f, 2.0f}});
    report("a3. dot behind, dot far right, dot far up: no note anywhere", countNotes(n) == 0);
  }
  {
    std::vector<Packed> nearLast = handNotes({{0.001f, 0.001f, 8.0f}, {0.001f, 0.001f, 3.0f}});
    std::vector<Packed> nearFirst = handNotes({{0.001f, 0.001f, 3.0f}, {0.001f, 0.001f, 8.0f}});
    report("a4. two dots on one pixel, nearer second: nearer wins",
           unpackDepth(nearLast[centre]) == 3.0f && unpackIndex(nearLast[centre]) == 1);
    report("a4. two dots on one pixel, nearer first: nearer wins",
           unpackDepth(nearFirst[centre]) == 3.0f && unpackIndex(nearFirst[centre]) == 0);
  }
  {
    std::vector<Packed> n = handNotes({{0.5f, 0.5f, 6.0f}, {0.5f, 0.5f, 6.0f}});
    float u = 500.0f * 0.5f / 6.0f + 320.0f, v = 500.0f * 0.5f / 6.0f + 240.0f;
    const int k = (int)floorf(v) * W + (int)floorf(u);
    report("a5. two dots at the same place: the smaller dot number wins", n[k] == packDepthIndex(6.0f, 0));
  }

  // ---- b. 1,000,000 dots, three poses, GPU vs CPU ----
  const int N = 1000000;
  std::vector<Point> pts(N);
  std::vector<Color> colors(N);
  unsigned int seed = 12345u;
  auto next = [&seed]() { seed = seed * 1664525u + 1013904223u; return (seed >> 8) * (1.0f / 16777216.0f); };
  for (int i = 0; i < N; i++) {
    pts[i] = Point{-20.0f + 40.0f * next(), -5.0f + 10.0f * next(), -10.0f + 70.0f * next()};
    colors[i] = Color{(unsigned char)(255 * next()), (unsigned char)(255 * next()), (unsigned char)(255 * next())};
  }
  struct PoseCase { const char* name; float x, y, z, yaw, pitch; };
  const PoseCase poses[3] = {
      {"origin, facing +z", 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
      {"(2, -1, 3), yaw 0.7, pitch -0.4", 2.0f, -1.0f, 3.0f, 0.7f, -0.4f},
      {"(0, 0, 30), turned around", 0.0f, 0.0f, 30.0f, 3.14159265f, 0.1f}};
  for (const PoseCase& p : poses) {
    const CameraModel cam = viewerCamera(p.x, p.y, p.z, p.yaw, p.pitch);
    std::vector<Packed> gpuNotes;
    std::vector<Color> gpuImage;
    drawGPU(pts, colors, cam, gpuNotes, gpuImage);
    const std::vector<Packed> cpuNotes = notesCPU(pts, cam);
    const std::vector<Color> cpuImage = pictureCPU(cpuNotes, colors);
    int notesDiffer = 0, pixelsDiffer = 0;
    for (int k = 0; k < W * H; k++) {
      notesDiffer += gpuNotes[k] != cpuNotes[k];
      pixelsDiffer += memcmp(&gpuImage[k], &cpuImage[k], sizeof(Color)) != 0;
    }
    printf("      %s: %d of %d pixels have a dot\n", p.name, countNotes(cpuNotes), W * H);
    printf("      GPU vs CPU notes: %d of %d differ\n", notesDiffer, W * H);
    printf("      GPU vs CPU picture: %d of %d differ\n", pixelsDiffer, W * H);
    char name[160];
    snprintf(name, sizeof name, "b. %s: GPU notes and picture equal the CPU's bit for bit", p.name);
    report(name, notesDiffer == 0 && pixelsDiffer == 0 && countNotes(cpuNotes) > 0);
  }

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
