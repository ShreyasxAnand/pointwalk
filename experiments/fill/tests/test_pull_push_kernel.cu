// GPU test: depthFromNotesKernel, pullKernel and pushKernel (hole filling) on a sparse
// 640 x 480 picture, against the same chain on the CPU with pullPixel / pushPixel, bit for bit.
#include <cstdio>
#include <cstring>
#include <vector>
#include "generic/kernels.cuh"   // Packed, packDepthIndex
#include "generic/launch.cuh"    // CHECK
#include "../fill_kernels.cuh"   // depthFromNotesKernel, pullKernel, pushKernel

int failures = 0;

void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

// Level sizes: halve (rounding up) until 1 x 1.
void levelSizes(int W, int H, std::vector<int>& w, std::vector<int>& h) {
  w = {W};
  h = {H};
  while (w.back() > 1 || h.back() > 1) {
    w.push_back((w.back() + 1) / 2);
    h.push_back((h.back() + 1) / 2);
  }
}

void fillCPU(std::vector<Color>& color0, std::vector<float>& depth0, int W, int H) {
  std::vector<int> w, h;
  levelSizes(W, H, w, h);
  std::vector<std::vector<Color>> color(w.size());
  std::vector<std::vector<float>> depth(w.size());
  color[0] = color0;
  depth[0] = depth0;
  for (size_t L = 1; L < w.size(); L++) {
    color[L].resize(w[L] * h[L]);
    depth[L].resize(w[L] * h[L]);
    for (int r = 0; r < h[L]; r++)
      for (int c = 0; c < w[L]; c++)
        pullPixel(color[L - 1].data(), depth[L - 1].data(), w[L - 1], h[L - 1], r, c,
                  color[L][r * w[L] + c], depth[L][r * w[L] + c]);
  }
  for (int L = (int)w.size() - 2; L >= 0; L--)
    for (int r = 0; r < h[L]; r++)
      for (int c = 0; c < w[L]; c++)
        pushPixel(color[L + 1].data(), depth[L + 1].data(), w[L + 1], h[L + 1], r, c,
                  color[L][r * w[L] + c], depth[L][r * w[L] + c]);
  color0 = color[0];
  depth0 = depth[0];
}

int main() {
  const int W = 640, H = 480, N = W * H;
  const Packed emptyNote = packDepthIndex(1e30f, 0);

  // A sparse picture: about 30% of pixels have a dot (colour and note), the rest are empty.
  std::vector<Color> image(N, Color{0, 0, 0});
  std::vector<Packed> notes(N, emptyNote);
  unsigned int seed = 99u;
  int dots = 0;
  for (int k = 0; k < N; k++) {
    seed = seed * 1664525u + 1013904223u;
    if ((seed >> 24) < 77) {
      image[k] = Color{(unsigned char)(seed >> 3), (unsigned char)(seed >> 11), (unsigned char)(seed >> 17)};
      notes[k] = packDepthIndex(1.0f + (seed % 6000) / 100.0f, (unsigned int)k);
      dots++;
    }
  }

  // ---- CPU ----
  std::vector<Color> cpuColor = image;
  std::vector<float> cpuDepth(N);
  for (int k = 0; k < N; k++) cpuDepth[k] = unpackDepth(notes[k]);
  fillCPU(cpuColor, cpuDepth, W, H);

  // ---- GPU: the same chain the viewer runs ----
  std::vector<int> w, h;
  levelSizes(W, H, w, h);
  std::vector<Color*> d_color(w.size());
  std::vector<float*> d_depth(w.size());
  for (size_t L = 0; L < w.size(); L++) {
    CHECK(cudaMalloc(&d_color[L], w[L] * h[L] * sizeof(Color)));
    CHECK(cudaMalloc(&d_depth[L], w[L] * h[L] * sizeof(float)));
    CHECK(cudaMemset(d_color[L], 0x7F, w[L] * h[L] * sizeof(Color)));   // garbage: every pixel must be written
    CHECK(cudaMemset(d_depth[L], 0x7F, w[L] * h[L] * sizeof(float)));
  }
  Packed* d_notes;
  CHECK(cudaMalloc(&d_notes, N * sizeof(Packed)));
  CHECK(cudaMemcpy(d_notes, notes.data(), N * sizeof(Packed), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_color[0], image.data(), N * sizeof(Color), cudaMemcpyHostToDevice));
  const int threads = 256;
  depthFromNotesKernel<<<(N + threads - 1) / threads, threads>>>(d_notes, N, d_depth[0]);
  for (size_t L = 1; L < w.size(); L++)
    pullKernel<<<(w[L] * h[L] + threads - 1) / threads, threads>>>(
        d_color[L - 1], d_depth[L - 1], w[L - 1], h[L - 1], d_color[L], d_depth[L], w[L], h[L]);
  for (int L = (int)w.size() - 2; L >= 0; L--)
    pushKernel<<<(w[L] * h[L] + threads - 1) / threads, threads>>>(
        d_color[L + 1], d_depth[L + 1], w[L + 1], h[L + 1], d_color[L], d_depth[L], w[L], h[L]);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  std::vector<Color> gpuColor(N);
  std::vector<float> gpuDepth(N);
  CHECK(cudaMemcpy(gpuColor.data(), d_color[0], N * sizeof(Color), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(gpuDepth.data(), d_depth[0], N * sizeof(float), cudaMemcpyDeviceToHost));

  int differ = 0, empty = 0, changed = 0;
  for (int k = 0; k < N; k++) {
    differ += memcmp(&gpuColor[k], &cpuColor[k], sizeof(Color)) != 0 || memcmp(&gpuDepth[k], &cpuDepth[k], 4) != 0;
    empty += gpuDepth[k] >= fillEmptyDepth;
    if (notes[k] != emptyNote && (memcmp(&gpuColor[k], &image[k], sizeof(Color)) != 0 ||
                                  gpuDepth[k] != unpackDepth(notes[k]))) changed++;
  }
  printf("      %zu levels, %d of %d pixels had a dot\n", w.size(), dots, N);
  printf("      GPU vs CPU: %d of %d differ\n", differ, N);
  report("g1. GPU colour and depth equal the CPU's bit for bit", differ == 0);
  report("g2. no pixel is empty after", empty == 0);
  report("g3. every pixel that had a dot keeps its colour and depth", changed == 0);

  for (size_t L = 0; L < w.size(); L++) {
    cudaFree(d_color[L]);
    cudaFree(d_depth[L]);
  }
  cudaFree(d_notes);
  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
