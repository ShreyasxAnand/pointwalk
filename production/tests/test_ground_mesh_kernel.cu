// GPU test: groundMeshKernel vs the same drawing on the CPU, bit for bit:
// hand cases, then a bumpy 200 x 200 grid with holes from three poses, with dots.

#include <cmath>
#include <cstdio>
#include <vector>
#include "../generic/ground.h"      // groundQuads
#include "../generic/kernels.cuh"   // colorKernel, groundMeshKernel
#include "../generic/launch.cuh"    // CHECK

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

const int W = 640, H = 480;
const Packed emptyNote = packDepthIndex(1e30f, 0);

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

// CPU version of colorKernel followed by groundMeshKernel.
std::vector<Packed> notesCPU(const std::vector<Point>& pts, const std::vector<float>& heights,
                             const HeightGrid& grid, const std::vector<int>& quads, const CameraModel& cam) {
  std::vector<Packed> notes(W * H, emptyNote);
  for (size_t i = 0; i < pts.size(); i++) {
    float xc, yc, zc, u, v;
    applyTransform(pts[i].x, pts[i].y, pts[i].z, cam.toCamera, xc, yc, zc);
    if (!cameraToPixel(xc, yc, zc, cam, u, v) || zc < viewerNearDepth) continue;
    const int px = (int)floorf(u), py = (int)floorf(v);
    if (px < 0 || px >= cam.width || py < 0 || py >= cam.height) continue;
    const Packed glued = packDepthIndex(zc, (unsigned int)i);
    if (glued < notes[py * cam.width + px]) notes[py * cam.width + px] = glued;
  }
  const unsigned int firstCellIndex = (unsigned int)pts.size();
  for (int quad : quads) {
    const int ix = quad % grid.nx, iz = quad / grid.nx;
    float u[4], v[4], depth[4];
    if (!groundQuadOnPicture(heights.data(), grid, ix, iz, cam, u, v, depth)) continue;
    for (int t = 0; t < 2; t++) {
      float tu[3], tv[3], td[3];
      for (int k = 0; k < 3; k++) {
        const int c = groundTriangleCorner(t, k);
        tu[k] = u[c]; tv[k] = v[c]; td[k] = depth[c];
      }
      const int pxLo = (int)fmaxf(floorf(fminf(tu[0], fminf(tu[1], tu[2])) - 0.5f), 0.0f);
      const int pyLo = (int)fmaxf(floorf(fminf(tv[0], fminf(tv[1], tv[2])) - 0.5f), 0.0f);
      const int pxHi = (int)fminf(floorf(fmaxf(tu[0], fmaxf(tu[1], tu[2])) + 0.5f), (float)(cam.width - 1));
      const int pyHi = (int)fminf(floorf(fmaxf(tv[0], fmaxf(tv[1], tv[2])) + 0.5f), (float)(cam.height - 1));
      for (int py = pyLo; py <= pyHi; py++)
        for (int px = pxLo; px <= pxHi; px++) {
          float depthHere;
          float weight[3];
          if (!triangleAtPixel(px + 0.5f, py + 0.5f, tu, tv, td, depthHere, weight)) continue;
          const int c = groundNearestCorner(t, weight);
          const unsigned int cell = (iz + (c >> 1)) * grid.nx + ix + (c & 1);
          const Packed glued = packDepthIndex(depthHere, firstCellIndex + cell);
          if (glued < notes[py * cam.width + px]) notes[py * cam.width + px] = glued;
        }
    }
  }
  return notes;
}

// The dots, then the ground, on the GPU.
std::vector<Packed> notesGPU(const std::vector<Point>& pts, const std::vector<float>& heights,
                             const HeightGrid& grid, const std::vector<int>& quads, const CameraModel& cam) {
  const int N = (int)pts.size(), numQuads = (int)quads.size();
  Point* d_pts = nullptr;
  float* d_heights;
  int* d_quads = nullptr;
  Packed* d_notes;
  if (N > 0) {
    CHECK(cudaMalloc(&d_pts, N * sizeof(Point)));
    CHECK(cudaMemcpy(d_pts, pts.data(), N * sizeof(Point), cudaMemcpyHostToDevice));
  }
  CHECK(cudaMalloc(&d_heights, heights.size() * sizeof(float)));
  CHECK(cudaMemcpy(d_heights, heights.data(), heights.size() * sizeof(float), cudaMemcpyHostToDevice));
  if (numQuads > 0) {
    CHECK(cudaMalloc(&d_quads, numQuads * sizeof(int)));
    CHECK(cudaMemcpy(d_quads, quads.data(), numQuads * sizeof(int), cudaMemcpyHostToDevice));
  }
  std::vector<Packed> notes(W * H, emptyNote);
  CHECK(cudaMalloc(&d_notes, W * H * sizeof(Packed)));
  CHECK(cudaMemcpy(d_notes, notes.data(), W * H * sizeof(Packed), cudaMemcpyHostToDevice));
  const int threads = 256;
  if (N > 0) colorKernel<<<(N + threads - 1) / threads, threads>>>(d_pts, N, cam, d_notes);
  if (numQuads > 0)
    groundMeshKernel<<<(numQuads + threads - 1) / threads, threads>>>(d_quads, numQuads, d_heights, grid, cam,
                                                                      (unsigned int)N, d_notes);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaMemcpy(notes.data(), d_notes, W * H * sizeof(Packed), cudaMemcpyDeviceToHost));
  cudaFree(d_pts);
  cudaFree(d_heights);
  cudaFree(d_quads);
  cudaFree(d_notes);
  return notes;
}

int countNotes(const std::vector<Packed>& notes) {
  int n = 0;
  for (Packed note : notes) n += note != emptyNote;
  return n;
}

// 200 x 200 cells of 0.1 m: x from -10 to 10, z from 0 to 20; floor at y 10.
HeightGrid testGrid() {
  HeightGrid grid;
  grid.x0 = -10.0f;
  grid.z0 = 0.0f;
  grid.cellSize = 0.1f;
  grid.nx = 200;
  grid.nz = 200;
  grid.floorY = 10.0f;
  return grid;
}

int main() {
  const HeightGrid grid = testGrid();
  const int numCells = grid.nx * grid.nz;
  const CameraModel level = viewerCamera(0, 0, 0, 0, 0);   // at the origin, facing +z

  // ---- a. Hand cases: flat ground 2 m under the camera (world y = 2, height 8) ----
  const std::vector<float> flat(numCells, 8.0f);
  const std::vector<int> flatQuads = groundQuads(flat, grid);
  {
    const std::vector<Packed> n = notesGPU({}, flat, grid, flatQuads, level);
    // Pixel (320, 400): its centre looks down by (400.5 - 240) / 500, so it meets y = 2 at depth 2 / 0.321.
    const float want = 2.0f / (160.5f / 500.0f);
    const float got = unpackDepth(n[400 * W + 320]);
    printf("      pixel (320, 400): depth %.4f m, expected %.4f m\n", got, want);
    report("a1. flat ground: the depth at pixel (320, 400) is right to 1 mm", std::fabs(got - want) < 0.001f);

    // The same pixel's ground point is x = 0.0062, z = 6.23: cell column 100, row 62.
    const unsigned int cell = unpackIndex(n[400 * W + 320]);
    report("a1. and its index is the cell under that point", cell == 62u * 200u + 100u);
    report("a1. the sky (row 100) has no note", n[100 * W + 320] == emptyNote);

    int holes = 0;   // rows 320..479 look at ground 4.2 to 12.4 m ahead: all inside the grid
    for (int py = 320; py < H; py++)
      for (int px = 0; px < W; px++) holes += n[py * W + px] == emptyNote;
    printf("      rows 320 to 479: %d of %d pixels have no note\n", holes, 160 * W);
    report("a2. the ground has no gaps: every pixel of rows 320 to 479 has a note", holes == 0);
  }
  {
    const std::vector<Packed> n = notesGPU({}, flat, grid, {}, level);
    report("a3. no quads: nothing is drawn", countNotes(n) == 0);
  }
  {
    // Dot 0 is 1 m under the ground on pixel (320, 400)'s ray, dot 1 is 1 m above it on the same ray.
    const float slope = 160.5f / 500.0f;
    const std::vector<Point> under = {{0.0f, 3.0f, 3.0f / slope}};
    const std::vector<Point> above = {{0.0f, 1.0f, 1.0f / slope}};
    const std::vector<Packed> nUnder = notesGPU(under, flat, grid, flatQuads, level);
    const std::vector<Packed> nAbove = notesGPU(above, flat, grid, flatQuads, level);
    report("a4. a dot under the ground is hidden by it", unpackIndex(nUnder[400 * W + 320]) >= 1u);
    report("a4. a dot above the ground hides it", unpackIndex(nAbove[400 * W + 320]) == 0u &&
           unpackDepth(nAbove[400 * W + 320]) == 1.0f / slope);
  }
  {
    // A camera 0.5 m above the ground: the ground nearer than viewerNearDepth is not drawn, the rest is.
    const CameraModel low = viewerCamera(0.0f, 1.5f, 5.0f, 0.0f, 0.0f);
    const std::vector<Packed> n = notesGPU({}, flat, grid, flatQuads, low);
    bool tooNear = false;
    for (Packed note : n) tooNear = tooNear || (note != emptyNote && unpackDepth(note) < viewerNearDepth);
    report("a5. camera 0.5 m above the ground: no note nearer than viewerNearDepth", !tooNear && countNotes(n) > 0);
  }

  // ---- b. Bumpy ground with holes, 200,000 dots, three poses, GPU vs CPU ----
  unsigned int seed = 12345u;
  auto next = [&seed]() { seed = seed * 1664525u + 1013904223u; return (seed >> 8) * (1.0f / 16777216.0f); };
  std::vector<float> bumpy(numCells);
  for (int k = 0; k < numCells; k++) {
    const int ix = k % grid.nx, iz = k / grid.nx;
    bumpy[k] = 8.0f + 0.3f * sinf(0.05f * ix) * cosf(0.07f * iz) + 0.03f * next();
    if (next() < 0.02f) bumpy[k] = heightGridNone;
  }
  const std::vector<int> quads = groundQuads(bumpy, grid);
  const int N = 200000;
  std::vector<Point> pts(N);
  for (int i = 0; i < N; i++) pts[i] = Point{-10.0f + 20.0f * next(), -2.0f + 5.0f * next(), 20.0f * next()};

  struct PoseCase { const char* name; float x, y, z, yaw, pitch; };
  const PoseCase poses[3] = {
      {"origin, facing +z", 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
      {"(2, 0.5, 3), yaw 0.7, pitch -0.4", 2.0f, 0.5f, 3.0f, 0.7f, -0.4f},
      {"(0, -6, 10), looking down", 0.0f, -6.0f, 10.0f, 0.3f, -1.2f}};
  for (const PoseCase& p : poses) {
    const CameraModel cam = viewerCamera(p.x, p.y, p.z, p.yaw, p.pitch);
    const std::vector<Packed> gpu = notesGPU(pts, bumpy, grid, quads, cam);
    const std::vector<Packed> cpu = notesCPU(pts, bumpy, grid, quads, cam);
    int differ = 0, ground = 0;
    for (int k = 0; k < W * H; k++) {
      differ += gpu[k] != cpu[k];
      ground += cpu[k] != emptyNote && unpackIndex(cpu[k]) >= (unsigned int)N;
    }
    printf("      %s: %d of %d pixels show ground, %d show a dot or ground\n", p.name, ground, W * H, countNotes(cpu));
    printf("      GPU vs CPU notes: %d of %d differ\n", differ, W * H);
    char name[160];
    snprintf(name, sizeof name, "b. %s: GPU notes equal the CPU's bit for bit", p.name);
    report(name, differ == 0 && ground > 0);
  }

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
