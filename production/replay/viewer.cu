// Usage: viewer <point-cloud file> [--ground <ground file> [--walk]] [--objects <objects file>] [--sky]: --sky paints empty pixels as sky; --ground draws build_ground's solid ground too;
// --walk keeps the camera eyeHeight above it wherever there is ground; --objects draws each object where its path has it at the clock time (a parked one always, at one pose).
// Prints "POINTWALK W H N", with --objects "POINTWALK W H N <last path time, s>"; each stdin line "<forward> <right> <up> <turn> <look> [<clock, s> [<ride 0|1> [<boxes 0|1>]]]"
// or "reset" gets "FRAME x y z yaw pitch kernelMs frameMs" + W*H*3 RGB bytes (top row first) on stdout; "quit" ends.
// With --objects a line "CLOCKFRAME f" (the recording frame nearest the clock) and a line "BOXES n" + per present object "type parked x z dirX dirZ halfWidth halfLength touching" comes before the bytes.
// ride 1: the camera sits in the ego's seat (with --ride-camera: at that camera) at the clock time; turn and
// look turn the head, the moves are ignored. --ride-camera <file>: its lens for every picture.
// "map" gets "MAP x0 z0 cellSize nx nz numPaths" + nx*nz*4 RGBA bytes (row iz = world z, alpha 0: no ground) + one
// line per path "type parked m x z x z ..." (world x-z of each entry's box centre).
// boxes 1: the box of every object seen in the picture (boxMinPixels of its own dots or more) is drawn over it as
// lines; signs and, when riding, the ego are left out; the ego has no dots and is drawn whenever it is present.
// --mark <track>: with boxes 1 that object's box is red and drawn whenever the object is present.
// "paths <paths file>" (generic/pathsfile.h) replaces every object's path; gets "PATHS 1", or "PATHS 0" and no change.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <chrono>
#include <vector>
#include "../generic/color.h"        // Color
#include "../generic/point.h"        // Point
#include "../generic/geometry.h"     // CameraModel, setPose, Packed, packDepthIndex, Pose, applyMove
#include "../generic/ground.h"       // groundQuads
#include "../generic/groundfile.h"   // readGround
#include "../generic/kernels.cuh"    // colorKernel, objectColorKernel, groundMeshKernel, resolveKernel, skyKernel
#include "../generic/launch.cuh"     // CHECK
#include "../generic/objectfile.h"   // readObjects
#include "../generic/pathsfile.h"    // readPaths
#include "../generic/pointcloud.h"   // readPointCloud
#include "../generic/ridecamerafile.h"  // readRideCamera
#include "../generic/worldstate.h"   // fixedEntries, objectsOnPicture, objectEntriesAt, pathEntryAt, ridePose, touchingPairs

// The lens, in pixels; --ride-camera replaces it
int W = 640, H = 480;
float fx = 500.0f, fy = 500.0f, cx = 320.0f, cy = 240.0f;

const float eyeHeight = 1.7f;   // metres above the ground, for --walk
const int boxMinPixels = 12;    // an object gets its box drawn if this many pixels of the picture show its dots

// The driver's eye in the ego's box frame (metres: left, up, ahead of the box centre); an estimate.
const float rideSeat[3] = {-0.4f, -0.4f, 0.34f};

// Draws the line a-b (camera frame, metres) over the picture, 2 pixels thick. The part nearer than
// cameraMinDepth is cut off; nothing hides it.
static void drawLine(Color* image, const CameraModel& cam, const float a[3], const float b[3], Color color) {
  float p[3] = {a[0], a[1], a[2]}, q[3] = {b[0], b[1], b[2]};
  const float nearZ = cameraMinDepth + 0.01f;
  if (p[2] < nearZ && q[2] < nearZ) return;
  if (p[2] < nearZ || q[2] < nearZ) {
    float* behind = p[2] < nearZ ? p : q;
    const float* ahead = p[2] < nearZ ? q : p;
    const float f = (nearZ - behind[2]) / (ahead[2] - behind[2]);
    for (int i = 0; i < 3; i++) behind[i] += f * (ahead[i] - behind[i]);
  }
  float u0, v0, u1, v1;
  if (!cameraToPixel(p[0], p[1], p[2], cam, u0, v0) || !cameraToPixel(q[0], q[1], q[2], cam, u1, v1)) return;
  // Keep the part inside the picture (Liang-Barsky), then step along it one pixel at a time.
  float t0 = 0.0f, t1 = 1.0f;
  const float du = u1 - u0, dv = v1 - v0;
  const float edgeP[4] = {-du, du, -dv, dv};
  const float edgeQ[4] = {u0, cam.width - 1.0f - u0, v0, cam.height - 1.0f - v0};
  for (int k = 0; k < 4; k++) {
    if (edgeP[k] == 0.0f) { if (edgeQ[k] < 0.0f) return; continue; }
    const float t = edgeQ[k] / edgeP[k];
    if (edgeP[k] < 0.0f) { if (t > t1) return; if (t > t0) t0 = t; }
    else { if (t < t0) return; if (t < t1) t1 = t; }
  }
  const float su = u0 + t0 * du, sv = v0 + t0 * dv, eu = u0 + t1 * du, ev = v0 + t1 * dv;
  const int steps = (int)fmaxf(fabsf(eu - su), fabsf(ev - sv)) + 1;
  for (int n = 0; n <= steps; n++) {
    const int u = (int)(su + (eu - su) * n / steps), v = (int)(sv + (ev - sv) * n / steps);
    for (int k = 0; k < 4; k++) {
      const int uu = u + (k & 1), vv = v + (k >> 1);
      if (uu >= 0 && uu < cam.width && vv >= 0 && vv < cam.height) image[vv * cam.width + uu] = color;
    }
  }
}

// Draws the 12 edges of a box (half sizes in its own frame) over the picture.
static void drawBox(Color* image, const CameraModel& cam, const Transform& boxToWorld, const float halfSize[3], Color color) {
  Transform boxToCamera;
  composeTransforms(boxToWorld, cam.toCamera, boxToCamera);
  float corner[8][3];
  for (int c = 0; c < 8; c++)
    applyTransform((c & 1 ? 1.0f : -1.0f) * halfSize[0], (c & 2 ? 1.0f : -1.0f) * halfSize[1], (c & 4 ? 1.0f : -1.0f) * halfSize[2],
                   boxToCamera, corner[c][0], corner[c][1], corner[c][2]);
  for (int c = 0; c < 8; c++)
    for (int bit = 1; bit <= 4; bit <<= 1)
      if (!(c & bit)) drawLine(image, cam, corner[c], corner[c | bit], color);
}

int main(int argc, char** argv) {
  const char* groundPath = nullptr;
  const char* objectsPath = nullptr;
  const char* rideCameraPath = nullptr;
  int markTrack = -1;
  bool walk = false;
  bool sky = false;
  bool badArgs = argc < 2;
  for (int a = 2; a < argc && !badArgs; a++) {
    if (strcmp(argv[a], "--ground") == 0 && a + 1 < argc) groundPath = argv[++a];
    else if (strcmp(argv[a], "--walk") == 0) walk = true;
    else if (strcmp(argv[a], "--objects") == 0 && a + 1 < argc) objectsPath = argv[++a];
    else if (strcmp(argv[a], "--sky") == 0) sky = true;
    else if (strcmp(argv[a], "--ride-camera") == 0 && a + 1 < argc) rideCameraPath = argv[++a];
    else if (strcmp(argv[a], "--mark") == 0 && a + 1 < argc) markTrack = atoi(argv[++a]);
    else badArgs = true;
  }
  if (badArgs || (walk && !groundPath) || (rideCameraPath && !objectsPath)) {
    fprintf(stderr, "usage: %s <point-cloud file> [--ground <ground file> [--walk]] [--objects <objects file> "
            "[--ride-camera <file>] [--mark <track>]] [--sky]\n", argv[0]);
    return 1;
  }
  const char* scenePath = argv[1];

  // ---- The ride camera, if asked for: its lens for every picture, its place in the ego box for riding ----
  Transform rideBoxToCamera = {};
  if (rideCameraPath) {
    CameraModel lens = {};
    if (!readRideCamera(rideCameraPath, lens, rideBoxToCamera)) return 1;
    W = lens.width; H = lens.height; fx = lens.fx; fy = lens.fy; cx = lens.cx; cy = lens.cy;
    fprintf(stderr, "viewer: ride camera lens %d x %d, fx %g\n", W, H, fx);
  }

  // ---- Load the dots and colours (readPointCloud prints its own errors) ----
  std::vector<Point> pts;
  std::vector<Color> colors;
  if (!readPointCloud(scenePath, pts, colors)) return 1;
  const int N = (int)pts.size();

  // ---- The ground, if asked for: heights and colours per cell, and the quads to draw ----
  HeightGrid grid = {};
  std::vector<float> heights;
  std::vector<Color> cellColors;
  std::vector<int> quads;
  if (groundPath) {
    if (!readGround(groundPath, grid, heights, cellColors)) return 1;
    quads = groundQuads(heights, grid);
    if ((long long)N + (long long)heights.size() > 0xFFFFFFFFLL) {
      fprintf(stderr, "viewer: %d dots + %zu cells do not fit in a note's index\n", N, heights.size());
      return 1;
    }
    fprintf(stderr, "viewer: ground %d x %d cells of %g m, %zu quads%s\n", grid.nx, grid.nz, grid.cellSize,
            quads.size(), walk ? ", walking" : "");
  }
  const int numCells = (int)heights.size();   // 0 without a ground
  const int numQuads = (int)quads.size();

  // ---- The objects, if asked for: every track's dots in one list, each with its track number and step ----
  ObjectSet objectSet;
  std::vector<Point> objectDots;
  std::vector<Color> objectColors;
  std::vector<int> dotObjects, dotSteps;
  double lastPathTime = 0.0;   // seconds: the latest entry of any path
  if (objectsPath) {
    if (!readObjects(objectsPath, objectSet)) return 1;
    for (size_t k = 0; k < objectSet.tracks.size(); k++) {
      const ObjectTrack& track = objectSet.tracks[k];
      const ObjectShape& shape = objectSet.shapes[track.shape];
      objectDots.insert(objectDots.end(), shape.dots.begin(), shape.dots.end());
      objectColors.insert(objectColors.end(), shape.colors.begin(), shape.colors.end());
      dotSteps.insert(dotSteps.end(), shape.steps.begin(), shape.steps.end());
      dotObjects.insert(dotObjects.end(), shape.dots.size(), (int)k);
      if (!track.entries.empty() && track.entries.back().time > lastPathTime) lastPathTime = track.entries.back().time;
    }
    if ((long long)N + numCells + (long long)objectDots.size() > 0xFFFFFFFFLL) {
      fprintf(stderr, "viewer: the dots, cells and %zu object dots do not fit in a note's index\n", objectDots.size());
      return 1;
    }
    fprintf(stderr, "viewer: %zu objects, %zu object dots, paths end at %.3f s\n", objectSet.tracks.size(),
            objectDots.size(), lastPathTime);
  }
  const int numObjects = (int)objectSet.tracks.size();   // 0 without objects
  std::vector<int> fixed = fixedEntries(objectSet);   // per object: the entry a parked one stays at, or -1
  if (objectsPath) {
    int parked = 0;
    for (int entry : fixed) parked += entry >= 0;
    fprintf(stderr, "viewer: %d of %d objects are parked: drawn at every clock time, at one pose\n", parked, numObjects);
  }
  const int numObjectDots = (int)objectDots.size();

  // ---- Send the scene to the GPU once. It stays there for every picture. ----
  Point* d_pts;
  Color* d_colors;
  Packed* d_notes;        // one note per box, rewritten for every picture
  Packed* d_emptyNotes;   // a spare set of empty notes, used to wipe d_notes quickly
  Color* d_image;
  CHECK(cudaMalloc(&d_pts, N * sizeof(Point)));
  // The dots' colours, then the cells', then the object dots'.
  CHECK(cudaMalloc(&d_colors, ((size_t)N + numCells + numObjectDots) * sizeof(Color)));
  CHECK(cudaMalloc(&d_notes, W * H * sizeof(Packed)));
  CHECK(cudaMalloc(&d_emptyNotes, W * H * sizeof(Packed)));
  CHECK(cudaMalloc(&d_image, W * H * sizeof(Color)));
  CHECK(cudaMemcpy(d_pts, pts.data(), N * sizeof(Point), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_colors, colors.data(), N * sizeof(Color), cudaMemcpyHostToDevice));
  float* d_heights = nullptr;
  int* d_quads = nullptr;
  if (numQuads > 0) {
    CHECK(cudaMemcpy(d_colors + N, cellColors.data(), numCells * sizeof(Color), cudaMemcpyHostToDevice));
    CHECK(cudaMalloc(&d_heights, numCells * sizeof(float)));
    CHECK(cudaMalloc(&d_quads, numQuads * sizeof(int)));
    CHECK(cudaMemcpy(d_heights, heights.data(), numCells * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_quads, quads.data(), numQuads * sizeof(int), cudaMemcpyHostToDevice));
  }

  Point* d_objectDots = nullptr;
  int* d_dotObjects = nullptr;
  int* d_dotSteps = nullptr;
  ObjectOnPicture* d_objects = nullptr;   // one row per object, rewritten for every picture
  if (numObjectDots > 0) {
    CHECK(cudaMemcpy(d_colors + N + numCells, objectColors.data(), numObjectDots * sizeof(Color), cudaMemcpyHostToDevice));
    CHECK(cudaMalloc(&d_objectDots, numObjectDots * sizeof(Point)));
    CHECK(cudaMalloc(&d_dotObjects, numObjectDots * sizeof(int)));
    CHECK(cudaMalloc(&d_dotSteps, numObjectDots * sizeof(int)));
    CHECK(cudaMalloc(&d_objects, numObjects * sizeof(ObjectOnPicture)));
    CHECK(cudaMemcpy(d_objectDots, objectDots.data(), numObjectDots * sizeof(Point), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_dotObjects, dotObjects.data(), numObjectDots * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_dotSteps, dotSteps.data(), numObjectDots * sizeof(int), cudaMemcpyHostToDevice));
  }
  std::vector<ObjectOnPicture> objectRows;
  std::vector<int> shownEntries;   // per object: the entry shown at the clock time, -1 if absent
  std::vector<std::pair<int, int>> touching;   // pairs of objects whose boxes touch at the clock time
  std::vector<char> isTouching;
  std::string boxesLine;
  double clockTime = 0.0;   // seconds since the recording's first frame
  int egoTrack = -1;        // the track of type objectEgo, -1 if none
  for (int k = 0; k < numObjects; k++)
    if (objectSet.shapes[objectSet.tracks[k].shape].type == objectEgo) egoTrack = k;
  bool riding = false;
  float headYaw = 0.0f, headPitch = 0.0f;   // radians, the head turned inside the car while riding

  const Packed emptyNote = packDepthIndex(1e30f, 0);   // "really far"
  std::vector<Packed> emptyNotes(W * H, emptyNote);
  CHECK(cudaMemcpy(d_emptyNotes, emptyNotes.data(), W * H * sizeof(Packed), cudaMemcpyHostToDevice));

  const int threads = 256;
  const int dotBlocks = (N + threads - 1) / threads;       // enough blocks to cover all N dots
  const int boxBlocks = (W * H + threads - 1) / threads;   // enough blocks to cover all W*H boxes
  const int quadBlocks = (numQuads + threads - 1) / threads;
  const int objectDotBlocks = (numObjectDots + threads - 1) / threads;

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
  if (objectsPath) printf("POINTWALK %d %d %d %f\n", W, H, N, lastPathTime);
  else printf("POINTWALK %d %d %d\n", W, H, N);
  fflush(stdout);
  fprintf(stderr, "viewer: ready, %d dots\n", N);

  char line[4096];
  bool showBoxes = false;   // the last line asked for the objects' boxes over the picture
  std::vector<Packed> hostNotes;     // the picture's notes on the CPU, fetched only when boxes are drawn
  std::vector<int> pixelsOfObject;   // per object: pixels of the picture won by its dots
  while (fgets(line, sizeof(line), stdin)) {
    if (strncmp(line, "quit", 4) == 0) break;

    // New paths for the same objects: all of them or none.
    if (strncmp(line, "paths ", 6) == 0) {
      line[strcspn(line, "\r\n")] = '\0';
      std::vector<std::vector<PathEntry>> entriesOfTrack;
      const bool ok = objectsPath && readPaths(line + 6, entriesOfTrack) && (int)entriesOfTrack.size() == numObjects;
      if (ok) {
        for (int k = 0; k < numObjects; k++) objectSet.tracks[k].entries = entriesOfTrack[k];
        fixed = fixedEntries(objectSet);
      }
      printf("PATHS %d\n", ok ? 1 : 0);
      fflush(stdout);
      continue;
    }

    // For the top-down map: the ground's cell colours and every object's path.
    if (strncmp(line, "map", 3) == 0) {
      const int numPaths = objectsPath ? numObjects : 0;
      printf("MAP %f %f %f %d %d %d\n", grid.x0, grid.z0, grid.cellSize, grid.nx, grid.nz, numPaths);
      std::vector<unsigned char> rgba((size_t)numCells * 4);
      for (int c = 0; c < numCells; c++) {
        rgba[4 * (size_t)c + 0] = cellColors[c].r;
        rgba[4 * (size_t)c + 1] = cellColors[c].g;
        rgba[4 * (size_t)c + 2] = cellColors[c].b;
        rgba[4 * (size_t)c + 3] = heights[c] == heightGridNone ? 0 : 255;
      }
      fwrite(rgba.data(), 1, rgba.size(), stdout);
      for (int k = 0; k < numPaths; k++) {
        const ObjectTrack& track = objectSet.tracks[k];
        printf("%d %d %zu", objectSet.shapes[track.shape].type, fixed[k] >= 0 ? 1 : 0, track.entries.size());
        for (const PathEntry& e : track.entries) printf(" %.2f %.2f", e.boxToWorld.t[0], e.boxToWorld.t[2]);
        printf("\n");
      }
      fflush(stdout);
      continue;
    }

    if (strncmp(line, "reset", 5) == 0) {
      pose = startPose;
    } else {
      float forward, right, up, turn, look;
      double newClock;
      int ride = 0, boxes = 0;
      const int got = sscanf(line, "%f %f %f %f %f %lf %d %d", &forward, &right, &up, &turn, &look, &newClock, &ride, &boxes);
      showBoxes = got == 8 && boxes == 1;
      const bool rideNow = got >= 7 && ride == 1 && egoTrack >= 0;
      if (rideNow && !riding) headYaw = headPitch = 0.0f;   // getting in: look straight ahead
      riding = rideNow;
      if (riding && got >= 5) {
        headYaw += turn;
        headPitch += look;
      } else if (got >= 5) {
        applyMove(pose, forward, right, up, turn, look);
      }
      if (got >= 6) clockTime = newClock;   // without it the clock stays where it was
      // Any other line moves nothing but still gets a picture, so both sides stay in step.
    }
    float groundY;
    bool atRideCamera = false;   // cam.toCamera comes from the ride camera, not from pose
    if (riding) {
      const ObjectTrack& ego = objectSet.tracks[egoTrack];
      const int entry = pathEntryAt(ego.entries.data(), (int)ego.entries.size(), clockTime);
      if (entry >= 0 && rideCameraPath) {
        // world -> box -> camera, then the head's turn; pose reports where that camera is.
        Transform worldToBox, worldToRide, head, cameraToWorld;
        invertTransform(ego.entries[entry].boxToWorld, worldToBox);
        composeTransforms(worldToBox, rideBoxToCamera, worldToRide);
        setPose(head, 0.0f, 0.0f, 0.0f, headYaw, headPitch);
        composeTransforms(worldToRide, head, cam.toCamera);
        invertTransform(cam.toCamera, cameraToWorld);
        pose.x = cameraToWorld.t[0]; pose.y = cameraToWorld.t[1]; pose.z = cameraToWorld.t[2];
        pose.yaw = atan2f(cam.toCamera.R[2][0], cam.toCamera.R[2][2]);
        pose.pitch = asinf(fmaxf(-1.0f, fminf(1.0f, -cam.toCamera.R[2][1])));
        atRideCamera = true;
      } else if (entry >= 0) {
        ridePose(ego.entries[entry].boxToWorld, rideSeat, pose);
        pose.yaw += headYaw;
        pose.pitch = headPitch;
      }
    } else if (walk && groundYAt(heights.data(), grid, pose.x, pose.z, groundY)) {
      pose.y = groundY - eyeHeight;
    }

    auto frameStart = std::chrono::steady_clock::now();
    if (!atRideCamera) setPose(cam.toCamera, pose.x, pose.y, pose.z, pose.yaw, pose.pitch);

    // Where every object is at the clock time, already joined with the camera.
    if (numObjectDots > 0) {
      objectsOnPicture(objectSet, fixed, clockTime, cam.toCamera, objectRows);
      CHECK(cudaMemcpy(d_objects, objectRows.data(), numObjects * sizeof(ObjectOnPicture), cudaMemcpyHostToDevice));
    }

    // Wipe the notes: copy the spare empty set over them (GPU to GPU, no trip to the CPU).
    CHECK(cudaMemcpy(d_notes, d_emptyNotes, W * H * sizeof(Packed), cudaMemcpyDeviceToDevice));

    CHECK(cudaEventRecord(kernelStart));
    colorKernel<<<dotBlocks, threads>>>(d_pts, N, cam, d_notes);             // pass 1: notes
    if (numQuads > 0)                                                        // the ground, into the same notes
      groundMeshKernel<<<quadBlocks, threads>>>(d_quads, numQuads, d_heights, grid, cam, (unsigned int)N, d_notes);
    if (numObjectDots > 0)                                                   // the objects, into the same notes
      objectColorKernel<<<objectDotBlocks, threads>>>(d_objectDots, d_dotObjects, d_dotSteps, numObjectDots, d_objects,
                                                      cam, (unsigned int)(N + numCells), d_notes);
    resolveKernel<<<boxBlocks, threads>>>(d_notes, d_colors, W * H, d_image); // pass 2: picture
    if (sky) skyKernel<<<boxBlocks, threads>>>(d_notes, cam, d_image);        // empty pixels: the sky
    CHECK(cudaEventRecord(kernelEnd));
    CHECK(cudaEventSynchronize(kernelEnd));
    CHECK(cudaGetLastError());
    float kernelMs = 0.0f;
    CHECK(cudaEventElapsedTime(&kernelMs, kernelStart, kernelEnd));

    CHECK(cudaMemcpy(image, d_image, W * H * sizeof(Color), cudaMemcpyDeviceToHost));
    float frameMs = std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - frameStart).count();

    printf("FRAME %f %f %f %f %f %f %f\n", pose.x, pose.y, pose.z, pose.yaw, pose.pitch, kernelMs, frameMs);
    // The recording frame nearest the clock, from every path entry; then, for the top-down map:
    // world x-z centre, the box's length axis (its z) in world x-z, half sizes.
    if (objectsPath) {
      int clockFrame = -1;
      double bestGap = 1e30;
      for (const ObjectTrack& track : objectSet.tracks)
        for (const PathEntry& e : track.entries) {
          const double gap = e.time > clockTime ? e.time - clockTime : clockTime - e.time;
          if (gap < bestGap) { bestGap = gap; clockFrame = e.frame; }
        }
      printf("CLOCKFRAME %d\n", clockFrame);
      objectEntriesAt(objectSet, fixed, clockTime, shownEntries);
      touchingPairs(objectSet, shownEntries, touching);
      isTouching.assign(numObjects, 0);
      for (const auto& p : touching) isTouching[p.first] = isTouching[p.second] = 1;
      int present = 0;
      boxesLine.clear();
      char item[160];
      for (int k = 0; k < numObjects; k++) {
        if (shownEntries[k] < 0) continue;
        const ObjectTrack& track = objectSet.tracks[k];
        const ObjectShape& shape = objectSet.shapes[track.shape];
        const Transform& b = track.entries[shownEntries[k]].boxToWorld;
        snprintf(item, sizeof(item), " %d %d %.3f %.3f %.4f %.4f %.3f %.3f %d", shape.type, fixed[k] >= 0 ? 1 : 0,
                 b.t[0], b.t[2], b.R[0][2], b.R[2][2], shape.halfSize[0], shape.halfSize[2], isTouching[k]);
        boxesLine += item;
        present++;
      }
      printf("BOXES %d%s\n", present, boxesLine.c_str());
      // The boxes over the picture: map colours, red for touching ones. Only objects the picture shows:
      // the notes say which object's dot won each pixel.
      if (showBoxes) {
        hostNotes.resize((size_t)W * H);
        CHECK(cudaMemcpy(hostNotes.data(), d_notes, (size_t)W * H * sizeof(Packed), cudaMemcpyDeviceToHost));
        pixelsOfObject.assign(numObjects, 0);
        const long long firstObjectDot = (long long)N + numCells;
        for (const Packed note : hostNotes) {
          const long long dot = (long long)unpackIndex(note) - firstObjectDot;
          if (dot >= 0 && dot < numObjectDots) pixelsOfObject[dotObjects[dot]]++;
        }
      }
      for (int k = 0; showBoxes && k < numObjects; k++) {
        if (shownEntries[k] < 0) continue;
        const ObjectShape& shape = objectSet.shapes[objectSet.tracks[k].shape];
        if (shape.type == objectSign || (riding && k == egoTrack)) continue;
        if (pixelsOfObject[k] < boxMinPixels && shape.type != objectEgo && k != markTrack) continue;
        Color color = {170, 170, 170};
        if (shape.type == objectVehicle) color = fixed[k] >= 0 ? Color{45, 95, 148} : Color{77, 163, 255};
        if (shape.type == objectPedestrian) color = {255, 184, 77};
        if (shape.type == objectCyclist) color = {125, 222, 106};
        if (shape.type == objectEgo) color = {255, 59, 59};
        if (isTouching[k] || k == markTrack) color = {255, 32, 32};
        drawBox(image, cam, objectSet.tracks[k].entries[shownEntries[k]].boxToWorld, shape.halfSize, color);
      }
    }
    fwrite(image, sizeof(Color), W * H, stdout);
    fflush(stdout);
  }

  cudaEventDestroy(kernelStart);
  cudaEventDestroy(kernelEnd);
  cudaFree(d_pts);
  cudaFree(d_colors);
  cudaFree(d_heights);
  cudaFree(d_quads);
  cudaFree(d_objectDots);
  cudaFree(d_dotObjects);
  cudaFree(d_dotSteps);
  cudaFree(d_objects);
  cudaFree(d_notes);
  cudaFree(d_emptyNotes);
  cudaFree(d_image);
  cudaFreeHost(image);
  return 0;
}
