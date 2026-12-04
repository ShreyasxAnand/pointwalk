// Usage: viewer <point-cloud file>; prints "POINTWALK W H N"; each stdin line "<forward> <right> <up> <turn> <look>"
// or "reset" gets "FRAME x y z yaw pitch kernelMs frameMs" + W*H*3 RGB bytes (top row first) on stdout; "quit" ends.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include "generic/color.h"        // Color
#include "generic/point.h"        // Point
#include "generic/geometry.h"     // CameraModel, setPose, Packed, packDepthIndex, Pose, applyMove
#include "generic/kernels.cuh"    // colorKernel, resolveKernel
#include "generic/launch.cuh"     // CHECK
#include "generic/pointcloud.h"   // readPointCloud

// The lens, in pixels
const int W = 640, H = 480;
const float fx = 500.0f, fy = 500.0f, cx = 320.0f, cy = 240.0f;

int main(int argc, char** argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s <point-cloud file>\n", argv[0]);
    return 1;
  }
  const char* scenePath = argv[1];

  // ---- Load the dots and colours (readPointCloud prints its own errors) ----
  std::vector<Point> pts;
  std::vector<Color> colors;
  if (!readPointCloud(scenePath, pts, colors)) return 1;
  const int N = (int)pts.size();

  // ---- Send the scene to the GPU once. It stays there for every picture. ----
  Point* d_pts;
  Color* d_colors;
  Packed* d_notes;        // one note per box, rewritten for every picture
  Packed* d_emptyNotes;   // a spare set of empty notes, used to wipe d_notes quickly
  Color* d_image;
  CHECK(cudaMalloc(&d_pts, N * sizeof(Point)));
  CHECK(cudaMalloc(&d_colors, N * sizeof(Color)));
  CHECK(cudaMalloc(&d_notes, W * H * sizeof(Packed)));
  CHECK(cudaMalloc(&d_emptyNotes, W * H * sizeof(Packed)));
  CHECK(cudaMalloc(&d_image, W * H * sizeof(Color)));
  CHECK(cudaMemcpy(d_pts, pts.data(), N * sizeof(Point), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_colors, colors.data(), N * sizeof(Color), cudaMemcpyHostToDevice));

  const Packed emptyNote = packDepthIndex(1e30f, 0);   // "really far"
  std::vector<Packed> emptyNotes(W * H, emptyNote);
  CHECK(cudaMemcpy(d_emptyNotes, emptyNotes.data(), W * H * sizeof(Packed), cudaMemcpyHostToDevice));

  const int threads = 256;
  const int dotBlocks = (N + threads - 1) / threads;       // enough blocks to cover all N dots
  const int boxBlocks = (W * H + threads - 1) / threads;   // enough blocks to cover all W*H boxes

  cudaEvent_t kernelStart, kernelEnd;                      // stopwatch for the two kernels
  CHECK(cudaEventCreate(&kernelStart));
  CHECK(cudaEventCreate(&kernelEnd));

  // ---- The camera: fixed lens, movable pose ----
  CameraModel cam;
  cam.width = W;
  cam.height = H;
  cam.fx = fx;
  cam.fy = fy;
  cam.cx = cx;
  cam.cy = cy;
  setPose(cam.toCamera, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);    // toCamera: world -> camera
  const Pose startPose = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};   // at the origin, facing +z, level
  Pose pose = startPose;

  Color* image;                                           // the picture, on the CPU side
  CHECK(cudaMallocHost(&image, W * H * sizeof(Color)));   // locked memory: the GPU can copy straight into it

  // ---- Say hello, then answer one line at a time until the input closes ----
  printf("POINTWALK %d %d %d\n", W, H, N);
  fflush(stdout);
  fprintf(stderr, "viewer: ready, %d dots\n", N);

  char line[256];
  while (fgets(line, sizeof(line), stdin)) {
    if (strncmp(line, "quit", 4) == 0) break;

    if (strncmp(line, "reset", 5) == 0) {
      pose = startPose;
    } else {
      float forward, right, up, turn, look;
      if (sscanf(line, "%f %f %f %f %f", &forward, &right, &up, &turn, &look) == 5) {
        applyMove(pose, forward, right, up, turn, look);
      }
      // Any other line moves nothing but still gets a picture, so both sides stay in step.
    }

    auto frameStart = std::chrono::steady_clock::now();
    setPose(cam.toCamera, pose.x, pose.y, pose.z, pose.yaw, pose.pitch);

    // Wipe the notes: copy the spare empty set over them (GPU to GPU, no trip to the CPU).
    CHECK(cudaMemcpy(d_notes, d_emptyNotes, W * H * sizeof(Packed), cudaMemcpyDeviceToDevice));

    CHECK(cudaEventRecord(kernelStart));
    colorKernel<<<dotBlocks, threads>>>(d_pts, N, cam, d_notes);             // pass 1: notes
    resolveKernel<<<boxBlocks, threads>>>(d_notes, d_colors, W * H, d_image); // pass 2: picture
    CHECK(cudaEventRecord(kernelEnd));
    CHECK(cudaEventSynchronize(kernelEnd));
    CHECK(cudaGetLastError());
    float kernelMs = 0.0f;
    CHECK(cudaEventElapsedTime(&kernelMs, kernelStart, kernelEnd));

    CHECK(cudaMemcpy(image, d_image, W * H * sizeof(Color), cudaMemcpyDeviceToHost));
    float frameMs = std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - frameStart).count();

    printf("FRAME %f %f %f %f %f %f %f\n", pose.x, pose.y, pose.z, pose.yaw, pose.pitch, kernelMs, frameMs);
    fwrite(image, sizeof(Color), W * H, stdout);
    fflush(stdout);
  }

  cudaEventDestroy(kernelStart);
  cudaEventDestroy(kernelEnd);
  cudaFree(d_pts);
  cudaFree(d_colors);
  cudaFree(d_notes);
  cudaFree(d_emptyNotes);
  cudaFree(d_image);
  cudaFreeHost(image);
  return 0;
}
