// GPU test: objectColorKernel vs the same pass on the CPU, bit for bit:
// hand cases, then 1,000,000 dots of 60 objects on top of notes that already hold a background.

#include <cmath>
#include <cstdio>
#include <vector>
#include "../generic/kernels.cuh"   // objectColorKernel
#include "../generic/launch.cuh"    // CHECK

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

const int W = 640, H = 480;
const Packed emptyNote = packDepthIndex(1e30f, 0);   // "really far": no dot here
const int centre = 240 * W + 320;                    // pixel (320, 240): straight ahead

// The viewer's lens. toCamera is filled with garbage: the kernel must not use it.
CameraModel lens() {
  CameraModel cam;
  cam.width = W;
  cam.height = H;
  cam.fx = 500.0f;
  cam.fy = 500.0f;
  cam.cx = 320.0f;
  cam.cy = 240.0f;
  setPose(cam.toCamera, 123.0f, -45.0f, 67.0f, 2.0f, 1.0f);
  return cam;
}

// An object turned by yaw (radians, about y) with its box centre at (x, y, z) in the camera frame.
ObjectOnPicture object(float x, float y, float z, float yaw, int present, int onlyStep) {
  ObjectOnPicture o;
  const float c = cosf(yaw), s = sinf(yaw);
  const float R[3][3] = {{c, 0.0f, s}, {0.0f, 1.0f, 0.0f}, {-s, 0.0f, c}};
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) o.boxToCamera.R[i][j] = R[i][j];
  o.boxToCamera.t[0] = x;
  o.boxToCamera.t[1] = y;
  o.boxToCamera.t[2] = z;
  o.present = present;
  o.onlyStep = onlyStep;
  return o;
}

// The dots of every object, as the kernel gets them.
struct Dots {
  std::vector<Point> boxPoints;
  std::vector<int> objects;
  std::vector<int> steps;
  void add(float x, float y, float z, int object, int step) {
    boxPoints.push_back(Point{x, y, z});
    objects.push_back(object);
    steps.push_back(step);
  }
};

// CPU version of objectColorKernel, onto notes that may already hold nearer or farther notes.
void notesCPU(const Dots& dots, const std::vector<ObjectOnPicture>& objects, const CameraModel& cam,
              unsigned int firstIndex, std::vector<Packed>& notes) {
  for (size_t i = 0; i < dots.boxPoints.size(); i++) {
    const ObjectOnPicture& o = objects[dots.objects[i]];
    if (!o.present) continue;
    if (o.onlyStep >= 0 && dots.steps[i] != o.onlyStep) continue;
    const Point p = dots.boxPoints[i];
    float xc, yc, zc, u, v;
    applyTransform(p.x, p.y, p.z, o.boxToCamera, xc, yc, zc);
    if (!cameraToPixel(xc, yc, zc, cam, u, v) || zc < viewerNearDepth) continue;
    const int px = (int)floorf(u), py = (int)floorf(v);
    if (px < 0 || px >= cam.width || py < 0 || py >= cam.height) continue;
    const Packed glued = packDepthIndex(zc, firstIndex + (unsigned int)i);
    Packed& note = notes[py * cam.width + px];
    if (glued < note) note = glued;
  }
}

// The kernel on the GPU, onto the notes given.
void notesGPU(const Dots& dots, const std::vector<ObjectOnPicture>& objects, const CameraModel& cam,
              unsigned int firstIndex, std::vector<Packed>& notes) {
  const int N = (int)dots.boxPoints.size();
  const int numObjects = (int)objects.size();
  Point* d_points;
  int* d_objects;
  int* d_steps;
  ObjectOnPicture* d_onPicture;
  Packed* d_notes;
  CHECK(cudaMalloc(&d_points, N * sizeof(Point)));
  CHECK(cudaMalloc(&d_objects, N * sizeof(int)));
  CHECK(cudaMalloc(&d_steps, N * sizeof(int)));
  CHECK(cudaMalloc(&d_onPicture, numObjects * sizeof(ObjectOnPicture)));
  CHECK(cudaMalloc(&d_notes, W * H * sizeof(Packed)));
  CHECK(cudaMemcpy(d_points, dots.boxPoints.data(), N * sizeof(Point), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_objects, dots.objects.data(), N * sizeof(int), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_steps, dots.steps.data(), N * sizeof(int), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_onPicture, objects.data(), numObjects * sizeof(ObjectOnPicture), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_notes, notes.data(), W * H * sizeof(Packed), cudaMemcpyHostToDevice));
  const int threads = 256;
  objectColorKernel<<<(N + threads - 1) / threads, threads>>>(d_points, d_objects, d_steps, N, d_onPicture, cam,
                                                             firstIndex, d_notes);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaMemcpy(notes.data(), d_notes, W * H * sizeof(Packed), cudaMemcpyDeviceToHost));
  cudaFree(d_points);
  cudaFree(d_objects);
  cudaFree(d_steps);
  cudaFree(d_onPicture);
  cudaFree(d_notes);
}

int countNotes(const std::vector<Packed>& notes) {
  int n = 0;
  for (Packed note : notes) n += note != emptyNote;
  return n;
}

// Draw a few dots on the GPU onto empty notes.
std::vector<Packed> handNotes(const Dots& dots, const std::vector<ObjectOnPicture>& objects, unsigned int firstIndex) {
  std::vector<Packed> notes(W * H, emptyNote);
  notesGPU(dots, objects, lens(), firstIndex, notes);
  return notes;
}

int main() {
  // ---- a. Hand cases ----
  {
    Dots d;
    d.add(0.0f, 0.0f, 5.0f, 0, 0);
    std::vector<Packed> n = handNotes(d, {object(0, 0, 0, 0, 1, -1)}, 0);
    report("a1. object at the camera, not turned, dot 5 m ahead in its box: centre holds (5 m, dot 0)",
           n[centre] == packDepthIndex(5.0f, 0));
    report("a1. and no other pixel has a note", countNotes(n) == 1);
  }
  {
    Dots d;
    d.add(0.0f, 0.0f, -2.0f, 0, 0);
    std::vector<Packed> n = handNotes(d, {object(0, 0, 10.0f, 0, 1, -1)}, 0);
    report("a2. object 10 m ahead, dot 2 m behind its centre: centre holds (8 m, dot 0)",
           n[centre] == packDepthIndex(8.0f, 0) && countNotes(n) == 1);
  }
  {
    // The object is 6 m ahead and 1 m right; the dot is at its centre.
    Dots d;
    d.add(0.0f, 0.0f, 0.0f, 0, 0);
    std::vector<Packed> n = handNotes(d, {object(1.0f, 0, 6.0f, 0, 1, -1)}, 0);
    const int k = 240 * W + (int)floorf(500.0f * 1.0f / 6.0f + 320.0f);
    report("a3. object 6 m ahead and 1 m right, dot at its centre: pixel (403, 240) holds (6 m, dot 0)",
           n[k] == packDepthIndex(6.0f, 0) && countNotes(n) == 1);
  }
  {
    // Dot 0 belongs to object 0 (not present), dot 1 to object 1 (present), on different pixels.
    Dots d;
    d.add(0.0f, 0.0f, 5.0f, 0, 0);
    d.add(1.0f, 0.0f, 5.0f, 1, 0);
    std::vector<Packed> n = handNotes(d, {object(0, 0, 0, 0, 0, -1), object(0, 0, 0, 0, 1, -1)}, 0);
    report("a4. an object that is not present draws nothing; the present one draws its dot",
           n[centre] == emptyNote && countNotes(n) == 1 && n[240 * W + 420] == packDepthIndex(5.0f, 1));
  }
  {
    // Three dots of one object at steps 2, 3, 4, on pixels 320, 370, 420 of row 240.
    Dots d;
    d.add(0.0f, 0.0f, 5.0f, 0, 2);
    d.add(0.5f, 0.0f, 5.0f, 0, 3);
    d.add(1.0f, 0.0f, 5.0f, 0, 4);
    std::vector<Packed> only = handNotes(d, {object(0, 0, 0, 0, 1, 3)}, 0);
    report("a5. onlyStep 3: only the step 3 dot is drawn",
           countNotes(only) == 1 && only[240 * W + 370] == packDepthIndex(5.0f, 1));
    std::vector<Packed> all = handNotes(d, {object(0, 0, 0, 0, 1, -1)}, 0);
    report("a5. onlyStep -1: all three dots are drawn",
           countNotes(all) == 3 && all[centre] == packDepthIndex(5.0f, 0) &&
           all[240 * W + 370] == packDepthIndex(5.0f, 1) && all[240 * W + 420] == packDepthIndex(5.0f, 2));
    std::vector<Packed> none = handNotes(d, {object(0, 0, 0, 0, 1, 7)}, 0);
    report("a5. onlyStep 7, which no dot has: nothing is drawn", countNotes(none) == 0);
  }
  {
    // Both dots are at their box centre; object 0 is 9 m ahead, object 1 is 4 m ahead.
    Dots d;
    d.add(0.0f, 0.0f, 0.0f, 0, 0);
    d.add(0.0f, 0.0f, 0.0f, 1, 0);
    std::vector<Packed> n = handNotes(d, {object(0, 0, 9.0f, 0, 1, -1), object(0, 0, 4.0f, 0, 1, -1)}, 0);
    report("a6. two objects on one pixel: the nearer object's dot wins", n[centre] == packDepthIndex(4.0f, 1));
  }
  {
    Dots d;
    d.add(0.0f, 0.0f, 5.0f, 0, 0);
    d.add(0.5f, 0.0f, 5.0f, 0, 0);
    std::vector<Packed> n = handNotes(d, {object(0, 0, 0, 0, 1, -1)}, 1000000u);
    report("a7. firstIndex 1000000: the notes hold dots 1000000 and 1000001",
           n[centre] == packDepthIndex(5.0f, 1000000u) && n[240 * W + 370] == packDepthIndex(5.0f, 1000001u));
  }
  {
    // The centre pixel already holds a background dot at 3 m; pixel 370 holds one at 20 m.
    Dots d;
    d.add(0.0f, 0.0f, 5.0f, 0, 0);
    d.add(0.5f, 0.0f, 5.0f, 0, 0);
    std::vector<Packed> n(W * H, emptyNote);
    n[centre] = packDepthIndex(3.0f, 77);
    n[240 * W + 370] = packDepthIndex(20.0f, 78);
    notesGPU(d, {object(0, 0, 0, 0, 1, -1)}, lens(), 100, n);
    report("a8. a nearer note already there is kept; a farther one is replaced",
           n[centre] == packDepthIndex(3.0f, 77) && n[240 * W + 370] == packDepthIndex(5.0f, 101));
  }
  {
    // Object 2 m ahead: dots 1.5 m and 1 m behind its centre are at 0.5 m and exactly 1 m from the camera.
    Dots d;
    d.add(0.0f, 0.0f, 3.0f, 0, 0);
    d.add(0.0f, 0.0f, -1.5f, 0, 0);
    d.add(0.0f, 0.0f, -1.0f, 0, 0);
    std::vector<Packed> n = handNotes(d, {object(0, 0, 2.0f, 0, 1, -1)}, 0);
    report("a9. dot at 0.5 m (nearer than viewerNearDepth) not drawn; dot at exactly 1 m drawn",
           n[centre] == packDepthIndex(viewerNearDepth, 2));
  }
  {
    // Object behind the camera, one far right, one far up.
    Dots d;
    d.add(0.0f, 0.0f, 0.0f, 0, 0);
    d.add(0.0f, 0.0f, 0.0f, 1, 0);
    d.add(0.0f, 0.0f, 0.0f, 2, 0);
    std::vector<Packed> n = handNotes(d, {object(0, 0, -5.0f, 0, 1, -1), object(10.0f, 0, 1.0f, 0, 1, -1),
                                          object(0, -9.0f, 2.0f, 0, 1, -1)}, 0);
    report("a10. object behind, object far right, object far up: no note anywhere", countNotes(n) == 0);
  }
  {
    // Object 10 m ahead, turned a quarter turn right: its forward (box z) points along the camera's x.
    Dots d;
    d.add(0.0f, 0.0f, 1.0f, 0, 0);
    std::vector<Packed> n = handNotes(d, {object(0, 0, 10.0f, 1.57079633f, 1, -1)}, 0);
    int at = -1;
    for (int k = 0; k < W * H; k++)
      if (n[k] != emptyNote) at = k;
    report("a11. object turned a quarter turn, dot 1 m along its forward: lands on row 240, right of centre",
           countNotes(n) == 1 && at / W == 240 && at % W > 320);
  }

  // ---- b. 1,000,000 dots of 60 objects over a background, GPU vs CPU ----
  const int N = 1000000, numObjects = 60;
  unsigned int seed = 2468u;
  auto next = [&seed]() { seed = seed * 1664525u + 1013904223u; return (seed >> 8) * (1.0f / 16777216.0f); };
  std::vector<ObjectOnPicture> objects(numObjects);
  int presentObjects = 0, oneStepObjects = 0;
  for (int k = 0; k < numObjects; k++) {
    const float x = -15.0f + 30.0f * next(), y = -2.0f + 4.0f * next(), z = -5.0f + 50.0f * next();
    const float yaw = 6.2831853f * next();
    const int present = k % 5 != 0;                         // every fifth object is not present
    const int onlyStep = k % 3 == 0 ? (int)(10 * next()) : -1;   // every third draws one step of 0 .. 9
    objects[k] = object(x, y, z, yaw, present, onlyStep);
    presentObjects += present;
    oneStepObjects += onlyStep >= 0;
  }
  Dots dots;
  for (int i = 0; i < N; i++) {
    const float x = -1.0f + 2.0f * next(), y = -1.0f + 2.0f * next(), z = -2.5f + 5.0f * next();
    dots.add(x, y, z, (int)(numObjects * next()) % numObjects, (int)(10 * next()) % 10);
  }
  // The background: every third pixel already has a note between 2 and 40 m.
  std::vector<Packed> background(W * H, emptyNote);
  for (int k = 0; k < W * H; k += 3) background[k] = packDepthIndex(2.0f + 38.0f * next(), (unsigned int)k);
  const unsigned int firstIndex = 5000000u;
  const CameraModel cam = lens();

  std::vector<Packed> gpuNotes = background, cpuNotes = background;
  notesGPU(dots, objects, cam, firstIndex, gpuNotes);
  notesCPU(dots, objects, cam, firstIndex, cpuNotes);
  int differ = 0, objectNotes = 0, backgroundKept = 0;
  for (int k = 0; k < W * H; k++) {
    differ += gpuNotes[k] != cpuNotes[k];
    objectNotes += cpuNotes[k] != emptyNote && unpackIndex(cpuNotes[k]) >= firstIndex;
    backgroundKept += cpuNotes[k] != emptyNote && cpuNotes[k] == background[k];
  }
  printf("      %d objects: %d present, %d draw one step\n", numObjects, presentObjects, oneStepObjects);
  printf("      CPU: %d pixels hold an object dot, %d keep their background note\n", objectNotes, backgroundKept);
  printf("      GPU vs CPU notes: %d of %d differ\n", differ, W * H);
  report("b. 1,000,000 dots of 60 objects: GPU notes equal the CPU's bit for bit",
         differ == 0 && objectNotes > 0 && backgroundKept > 0);

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
