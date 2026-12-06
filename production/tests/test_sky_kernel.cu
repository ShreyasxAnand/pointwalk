// GPU test: skyKernel vs the same pass on the CPU, bit for bit: empty pixels get the sky, the rest are left alone.

#include <cstdio>
#include <cstring>
#include <vector>
#include "../generic/kernels.cuh"   // skyKernel
#include "../generic/launch.cuh"    // CHECK

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

const int W = 640, H = 480;
const Packed emptyNote = packDepthIndex(1e30f, 0);

int main() {
  // Every third pixel holds a dot; the picture arrives all red, as if resolveKernel had painted it.
  std::vector<Packed> notes(W * H, emptyNote);
  for (int k = 0; k < W * H; k += 3) notes[k] = packDepthIndex(5.0f, (unsigned int)k);
  const Color red = {255, 0, 0};
  struct PoseCase { const char* name; float yaw, pitch; };
  const PoseCase poses[3] = {{"level", 0.0f, 0.0f}, {"yaw 0.7, tilted 0.4 up", 0.7f, 0.4f}, {"tilted 1.2 down", 2.0f, -1.2f}};

  Packed* d_notes;
  Color* d_image;
  CHECK(cudaMalloc(&d_notes, W * H * sizeof(Packed)));
  CHECK(cudaMalloc(&d_image, W * H * sizeof(Color)));
  CHECK(cudaMemcpy(d_notes, notes.data(), W * H * sizeof(Packed), cudaMemcpyHostToDevice));
  for (const PoseCase& p : poses) {
    CameraModel cam;
    cam.width = W;
    cam.height = H;
    cam.fx = 500.0f;
    cam.fy = 500.0f;
    cam.cx = 320.0f;
    cam.cy = 240.0f;
    setPose(cam.toCamera, 3.0f, -2.0f, 7.0f, p.yaw, p.pitch);

    std::vector<Color> cpu(W * H, red), gpu(W * H, red);
    for (int k = 0; k < W * H; k++)
      if (unpackDepth(notes[k]) >= 1e29f) cpu[k] = skyColor(pixelUp(k % W + 0.5f, k / W + 0.5f, cam));

    CHECK(cudaMemcpy(d_image, gpu.data(), W * H * sizeof(Color), cudaMemcpyHostToDevice));
    const int threads = 256;
    skyKernel<<<(W * H + threads - 1) / threads, threads>>>(d_notes, cam, d_image);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(gpu.data(), d_image, W * H * sizeof(Color), cudaMemcpyDeviceToHost));

    int differ = 0, dotsChanged = 0, skyLeftRed = 0;
    for (int k = 0; k < W * H; k++) {
      differ += memcmp(&gpu[k], &cpu[k], sizeof(Color)) != 0;
      const bool isRed = memcmp(&gpu[k], &red, sizeof(Color)) == 0;
      if (k % 3 == 0) dotsChanged += !isRed; else skyLeftRed += isRed;
    }
    printf("      %s: GPU vs CPU picture: %d of %d differ; pixels with a dot changed: %d; empty pixels not painted: %d\n",
           p.name, differ, W * H, dotsChanged, skyLeftRed);
    char name[160];
    snprintf(name, sizeof name, "%s: the GPU picture equals the CPU's, dots untouched, every empty pixel painted", p.name);
    report(name, differ == 0 && dotsChanged == 0 && skyLeftRed == 0);
  }
  cudaFree(d_notes);
  cudaFree(d_image);

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
