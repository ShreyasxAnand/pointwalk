// Drives every moving vehicle of an objects file along its own recorded path, one step per recorded frame,
// and writes the objects file of that run ("-": none). Usage: drive <objects file> <objects file out | -> [--paths <paths file out>] [--no-drive]
// [--no-reaction] [--drive-ego] [--only-ego] [--min-gap <metres>] [--stop <track> <seconds>].. [--ground <ground file>] [--bend <track> <entry> <dx> <dz> <reach>]..
// --no-drive: nobody is driven. --only-ego: only the Waymo car is. --bend: first, that track's path is moved (bendPath, aimPath), and with --ground kept on the ground.

#include <algorithm>   // sort, min, max
#include <cmath>
#include <cstdio>
#include <cstdlib>     // atoi, atof
#include <cstring>     // strcmp
#include <map>
#include <set>
#include <utility>
#include <vector>
#include "../generic/groundfile.h"   // readGround
#include "../generic/objectfile.h"   // ObjectSet, readObjects, writeObjects
#include "../generic/pathsfile.h"    // writePaths
#include "../generic/worldstate.h"   // pathIsParked, fixedEntries, objectEntriesAt, groundBoxOf, touchingPairs
#include "idm.h"                     // IdmSettings, idmAcceleration, stepCar
#include "leader.h"                  // RoadUser, Leader, boxOnPath, leaderOnPath
#include "paths.h"                   // pathDistances, poseAtDistance, bendPath, aimPath

// The driver every car gets. desiredSpeed is not used as a fixed number: the recorded speed takes its place.
IdmSettings driver = {INFINITY, 1.5f, 2.0f, 1.5f, 2.0f};   // --min-gap changes minGap
const float lookAhead = 60.0f;      // metres of path searched for a leader
const float lookStride = 0.25f;     // metres between the places tried
const float stopBraking = 3.0f;     // m/s^2, how hard a car told to stop brakes
const float endSlack = 0.5f;        // metres: this close to its path's end after its recorded time, a car leaves

// One move of a path asked for with --bend: entry `entry` goes (dx, dz) metres, its neighbours up to `reach` entries away less.
struct Bend {
  int track, entry;
  float dx, dz;
  int reach;   // 0: the whole path moves
};

// One driven car: its recorded path as distances, and where it is on it now.
struct DrivenCar {
  int track;
  std::vector<PathEntry> recorded;   // the path it follows
  std::vector<float> distances;      // pathDistances of recorded
  std::vector<PathEntry> driven;     // the entries of this run
  float distance = 0.0f;             // metres along the path now
  float speed = 0.0f;                // m/s now
  bool started = false, finished = false;
  float worstLag = 0.0f;             // metres behind the recording, the most over the run
  int heldBackSteps = 0;             // steps in which a leader made it slower than the recording
  std::map<int, int> heldBackBy;     // leader's track -> steps it held this car back
};

// Metres along the recorded path at `time` (seconds): straight between the two entries around it.
static float recordedDistanceAt(const DrivenCar& car, double time) {
  const int n = static_cast<int>(car.recorded.size());
  if (time <= car.recorded[0].time) return car.distances[0];
  for (int i = 1; i < n; i++) {
    if (time > car.recorded[i].time) continue;
    const double span = car.recorded[i].time - car.recorded[i - 1].time;
    const float fraction = span > 0.0 ? static_cast<float>((time - car.recorded[i - 1].time) / span) : 1.0f;
    return car.distances[i - 1] + fraction * (car.distances[i] - car.distances[i - 1]);
  }
  return car.distances[n - 1];
}

// Recorded m/s over the step previousTime -> time; after the recorded path's last time, its last speed.
static float recordedSpeedOver(const DrivenCar& car, double previousTime, double time) {
  const int n = static_cast<int>(car.recorded.size());
  if (time > car.recorded[n - 1].time) {
    previousTime = car.recorded[n - 2].time;
    time = car.recorded[n - 1].time;
  }
  return (recordedDistanceAt(car, time) - recordedDistanceAt(car, previousTime)) / static_cast<float>(time - previousTime);
}

// Ground velocity (world x-z, m/s) of a recorded track at entry e: from e to the next entry, or from the one before.
static void recordedVelocity(const ObjectTrack& track, int e, float& vx, float& vz) {
  vx = vz = 0.0f;
  const int n = static_cast<int>(track.entries.size());
  if (n < 2) return;
  const int a = e + 1 < n ? e : e - 1;
  const PathEntry& from = track.entries[a];
  const PathEntry& to = track.entries[a + 1];
  const float dt = static_cast<float>(to.time - from.time);
  if (dt <= 0.0f) return;
  vx = (to.boxToWorld.t[0] - from.boxToWorld.t[0]) / dt;
  vz = (to.boxToWorld.t[2] - from.boxToWorld.t[2]) / dt;
}

int main(int argc, char** argv) {
  bool react = true, driveEgo = false, drive = true, onlyEgo = false;
  const char* pathsOut = nullptr;
  const char* groundPath = nullptr;
  std::vector<Bend> bends;
  std::map<int, double> stopTimeOfTrack;   // tracks told to stop, and from when (seconds)
  std::vector<const char*> files;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--no-reaction")) react = false;
    else if (!strcmp(argv[i], "--drive-ego")) driveEgo = true;
    else if (!strcmp(argv[i], "--only-ego")) driveEgo = onlyEgo = true;
    else if (!strcmp(argv[i], "--no-drive")) drive = false;
    else if (!strcmp(argv[i], "--paths") && i + 1 < argc) pathsOut = argv[++i];
    else if (!strcmp(argv[i], "--ground") && i + 1 < argc) groundPath = argv[++i];
    else if (!strcmp(argv[i], "--bend") && i + 5 < argc) {
      bends.push_back({atoi(argv[i + 1]), atoi(argv[i + 2]), static_cast<float>(atof(argv[i + 3])),
                       static_cast<float>(atof(argv[i + 4])), atoi(argv[i + 5])});
      i += 5;
    }
    else if (!strcmp(argv[i], "--min-gap") && i + 1 < argc) driver.minGap = static_cast<float>(atof(argv[++i]));
    else if (!strcmp(argv[i], "--stop") && i + 2 < argc) { stopTimeOfTrack[atoi(argv[i + 1])] = atof(argv[i + 2]); i += 2; }
    else files.push_back(argv[i]);
  }
  if (files.size() != 2) {
    fprintf(stderr, "usage: %s <objects file> <objects file out | -> [--paths <paths file out>] [--no-drive] [--no-reaction] "
            "[--drive-ego] [--only-ego] [--min-gap <metres>] [--stop <track> <seconds>].. [--ground <ground file>] "
            "[--bend <track> <entry> <dx> <dz> <reach>]..\n", argv[0]);
    return 1;
  }
  ObjectSet set;
  if (!readObjects(files[0], set)) return 1;
  const int numTracks = static_cast<int>(set.tracks.size());
  for (const auto& st : stopTimeOfTrack) {
    if (st.first >= 0 && st.first < numTracks && set.tracks[st.first].entries.size() >= 2) continue;
    fprintf(stderr, "--stop: track %d does not exist or has no path\n", st.first);
    return 1;
  }
  std::vector<int> fixed = fixedEntries(set);

  // Every recorded time, once (the frames), in order.
  std::map<int, double> timeOfFrame;
  for (const ObjectTrack& t : set.tracks)
    for (const PathEntry& e : t.entries) timeOfFrame[e.frame] = e.time;

  // The recording's own touching pairs, per frame: a crash is a pair that touches in the run and not here.
  std::map<int, std::set<std::pair<int, int>>> recordedPairsOfFrame;
  std::set<std::pair<int, int>> recordedPairs;
  {
    std::vector<int> entries;
    std::vector<std::pair<int, int>> pairs;
    for (const auto& ft : timeOfFrame) {
      objectEntriesAt(set, fixed, ft.second, entries);
      touchingPairs(set, entries, pairs);
      recordedPairsOfFrame[ft.first].insert(pairs.begin(), pairs.end());
      recordedPairs.insert(pairs.begin(), pairs.end());
    }
  }

  // The path edits, in the order given. The pairs above stay the untouched recording's.
  if (!bends.empty()) {
    HeightGrid grid;
    std::vector<float> heights;
    std::vector<Color> cellColors;
    if (groundPath && !readGround(groundPath, grid, heights, cellColors)) return 1;
    for (const Bend& bend : bends) {
      if (bend.track < 0 || bend.track >= numTracks || bend.entry < 0 ||
          bend.entry >= static_cast<int>(set.tracks[bend.track].entries.size())) {
        fprintf(stderr, "--bend: track %d has no entry %d\n", bend.track, bend.entry);
        return 1;
      }
      std::vector<PathEntry>& entries = set.tracks[bend.track].entries;
      const std::vector<PathEntry> before = entries;
      const int numEntries = static_cast<int>(entries.size());
      bendPath(entries.data(), numEntries, bend.entry, bend.dx, bend.dz, bend.reach);
      if (bend.reach > 0) aimPath(entries.data(), numEntries, bend.entry - bend.reach, bend.entry + bend.reach);
      // A moved entry keeps its height above the ground, where there is ground under both places.
      for (int i = 0; groundPath && i < numEntries; i++) {
        const float* was = before[i].boxToWorld.t;
        float* now = entries[i].boxToWorld.t;
        float groundWas, groundNow;
        if (was[0] == now[0] && was[2] == now[2]) continue;
        if (groundYAt(heights.data(), grid, was[0], was[2], groundWas) && groundYAt(heights.data(), grid, now[0], now[2], groundNow))
          now[1] += groundNow - groundWas;
      }
    }
    fixed = fixedEntries(set);
  }

  // Driven: vehicles that are not parked and have a path to follow, and the track told to stop.
  std::vector<DrivenCar> cars;
  std::vector<int> carOfTrack(numTracks, -1);
  for (int k = 0; k < numTracks; k++) {
    const ObjectTrack& track = set.tracks[k];
    const int numEntries = static_cast<int>(track.entries.size());
    const bool movingVehicle = !onlyEgo && set.shapes[track.shape].type == objectVehicle && numEntries >= 2 &&
                               !pathIsParked(track.entries.data(), numEntries, objectVehicle);
    const bool drivenEgo = driveEgo && set.shapes[track.shape].type == objectEgo && numEntries >= 2;
    if (!drive || (!movingVehicle && !drivenEgo && !stopTimeOfTrack.count(k))) continue;
    DrivenCar car;
    car.track = k;
    car.recorded = track.entries;
    pathDistances(car.recorded.data(), numEntries, car.distances);
    carOfTrack[k] = static_cast<int>(cars.size());
    cars.push_back(car);
  }

  double previousTime = 0.0;
  bool first = true;
  std::vector<int> entriesBefore;
  std::vector<RoadUser> users, others;
  std::vector<int> trackOfUser, trackOfOther;
  std::vector<float> accelerations(cars.size());
  for (const auto& ft : timeOfFrame) {
    const int frame = ft.first;
    const double time = ft.second;
    const float dt = static_cast<float>(time - previousTime);

    if (!first) {
      // Everybody at previousTime: recorded objects from the recording, driven cars from their state.
      users.clear();
      trackOfUser.clear();
      if (react) {
        objectEntriesAt(set, fixed, previousTime, entriesBefore);
        for (int k = 0; k < numTracks; k++) {
          const ObjectShape& shape = set.shapes[set.tracks[k].shape];
          if (carOfTrack[k] >= 0 || entriesBefore[k] < 0 || shape.type == objectSign) continue;
          RoadUser u;
          u.box = groundBoxOf(set.tracks[k].entries[entriesBefore[k]], shape);
          if (fixed[k] >= 0) u.vx = u.vz = 0.0f;
          else recordedVelocity(set.tracks[k], entriesBefore[k], u.vx, u.vz);
          users.push_back(u);
          trackOfUser.push_back(k);
        }
        for (const DrivenCar& car : cars) {
          if (!car.started || car.finished) continue;
          RoadUser u;
          if (!boxOnPath(car.recorded.data(), car.distances.data(), static_cast<int>(car.recorded.size()),
                         set.shapes[set.tracks[car.track].shape].halfSize, car.distance, u.box)) continue;
          u.vx = car.speed * u.box.dirX;
          u.vz = car.speed * u.box.dirZ;
          users.push_back(u);
          trackOfUser.push_back(car.track);
        }
      }

      // Every car decides from the same moment, then they all move.
      for (size_t c = 0; c < cars.size(); c++) {
        DrivenCar& car = cars[c];
        if (!car.started || car.finished) continue;
        float wantedSpeed = recordedSpeedOver(car, previousTime, time);
        const auto stop = stopTimeOfTrack.find(car.track);
        if (stop != stopTimeOfTrack.end() && time >= stop->second) wantedSpeed = std::min(wantedSpeed, std::max(0.0f, car.speed - stopBraking * dt));
        float acceleration = (wantedSpeed - car.speed) / dt;
        if (react) {
          others.clear();
          trackOfOther.clear();
          for (size_t u = 0; u < users.size(); u++) {
            // Boxes that touch somewhere in the recording are joined (a truck and its trailer) or noise: not leaders.
            const int other = trackOfUser[u];
            if (other == car.track || recordedPairs.count({std::min(other, car.track), std::max(other, car.track)})) continue;
            others.push_back(users[u]);
            trackOfOther.push_back(trackOfUser[u]);
          }
          const Leader leader = leaderOnPath(car.recorded.data(), car.distances.data(), static_cast<int>(car.recorded.size()),
                                             set.shapes[set.tracks[car.track].shape].halfSize, car.distance,
                                             others.data(), static_cast<int>(others.size()), lookAhead, lookStride);
          if (leader.index >= 0) {
            const float following = idmAcceleration(car.speed, std::max(leader.gap, 0.01f), leader.speed, driver);
            if (following < acceleration) {
              acceleration = following;
              car.heldBackSteps++;
              car.heldBackBy[trackOfOther[leader.index]]++;
            }
          }
        }
        accelerations[c] = acceleration;
      }
      for (size_t c = 0; c < cars.size(); c++)
        if (cars[c].started && !cars[c].finished) stepCar(cars[c].distance, cars[c].speed, accelerations[c], dt);
    }

    for (DrivenCar& car : cars) {
      if (car.finished || time < car.recorded.front().time) continue;
      if (!car.started) {
        car.started = true;
        car.distance = recordedDistanceAt(car, time);
        car.speed = recordedSpeedOver(car, car.recorded[0].time, car.recorded[1].time);
      }
      const bool recordingOver = time > car.recorded.back().time;
      if (recordingOver && (!react || car.distance >= car.distances.back() - endSlack)) { car.finished = true; continue; }
      if (!recordingOver) car.worstLag = std::max(car.worstLag, recordedDistanceAt(car, time) - car.distance);
      PathEntry entry;
      entry.frame = frame;
      entry.time = time;
      if (!poseAtDistance(car.recorded.data(), car.distances.data(), static_cast<int>(car.recorded.size()),
                          car.distance, entry.boxToWorld)) {
        car.finished = true;
        continue;
      }
      car.driven.push_back(entry);
    }
    previousTime = time;
    first = false;
  }

  // How far the run is from the recording: per written entry, against the recorded entry of the same frame.
  long long compared = 0, written = 0, recordedEntries = 0, turnsDiffer = 0;
  float worst = 0.0f;
  int worstTrack = -1, worstFrame = -1;
  for (const DrivenCar& car : cars) {
    std::map<int, const PathEntry*> recordedOfFrame;
    for (const PathEntry& e : car.recorded) recordedOfFrame[e.frame] = &e;
    recordedEntries += static_cast<long long>(car.recorded.size());
    for (const PathEntry& e : car.driven) {
      written++;
      const auto found = recordedOfFrame.find(e.frame);
      if (found == recordedOfFrame.end()) continue;
      compared++;
      const float* a = e.boxToWorld.t;
      const float* b = found->second->boxToWorld.t;
      const float d = sqrtf((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
      if (d > worst) { worst = d; worstTrack = car.track; worstFrame = e.frame; }
      bool sameTurn = true;
      for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) sameTurn = sameTurn && e.boxToWorld.R[i][j] == found->second->boxToWorld.R[i][j];
      turnsDiffer += !sameTurn;
    }
  }
  printf("%d tracks, %zu frames; driven: %zu%s\n", numTracks, timeOfFrame.size(), cars.size(),
         !drive ? "" : react ? ", reacting to who is ahead" : ", no reaction");
  if (!bends.empty()) printf("path edits: %zu\n", bends.size());
  if (react && drive) printf("driver: time gap %.1f s, min gap %.1f m, max accel %.1f, comfort brake %.1f m/s^2\n", driver.timeGap, driver.minGap, driver.maxAccel, driver.comfortBrake);
  for (const auto& st : stopTimeOfTrack) printf("track %d told to stop from %.1f s (braking %.1f m/s^2)\n", st.first, st.second, stopBraking);
  printf("entries: %lld recorded, %lld written, %lld compared (same frame in both)\n", recordedEntries, written, compared);
  printf("run vs recording: largest centre difference %.4f m (track %d, frame %d); rotations that differ: %lld of %lld\n",
         worst, worstTrack, worstFrame, turnsDiffer, compared);

  // Who was held back, and by how much.
  std::vector<std::pair<float, int>> byLag;
  int heldBackCars = 0, over1m = 0;
  for (size_t c = 0; c < cars.size(); c++) {
    heldBackCars += cars[c].heldBackSteps > 0;
    over1m += cars[c].worstLag > 1.0f;
    byLag.push_back({cars[c].worstLag, static_cast<int>(c)});
  }
  std::sort(byLag.rbegin(), byLag.rend());
  printf("held back by a leader: %d of %zu cars; more than 1 m behind the recording at some time: %d\n", heldBackCars, cars.size(), over1m);
  const char* typeNames[6] = {"unknown", "vehicle", "pedestrian", "sign", "cyclist", "ego"};
  for (size_t i = 0; i < byLag.size() && byLag[i].first > 1.0f; i++) {
    const DrivenCar& car = cars[byLag[i].second];
    printf("  track %d%s: at most %.1f m behind, held back in %d steps, by", car.track,
           set.shapes[set.tracks[car.track].shape].type == objectEgo ? " (ego)" : "", car.worstLag, car.heldBackSteps);
    for (const auto& by : car.heldBackBy) {
      const int type = set.shapes[set.tracks[by.first].shape].type;
      printf(" %d (%s%s%s, %d steps)", by.first, typeNames[type >= 0 && type <= 5 ? type : 0],
             carOfTrack[by.first] >= 0 ? ", driven" : "", fixed[by.first] >= 0 ? ", parked" : "", by.second);
    }
    printf("\n");
  }

  for (DrivenCar& car : cars) set.tracks[car.track].entries = car.driven;
  const char* problem = objectSetProblem(set);
  if (problem) {
    fprintf(stderr, "the run's object set is not valid: %s\n", problem);
    return 1;
  }

  // Crashes: pairs that touch in the run at a frame where they did not touch in the recording.
  const std::vector<int> fixedAfter = fixedEntries(set);
  std::vector<int> entries;
  std::vector<std::pair<int, int>> pairs;
  std::map<std::pair<int, int>, int> framesOfNewPair;
  std::map<std::pair<int, int>, int> firstFrameOfNewPair;
  long long runPairFrames = 0;
  for (const auto& ft : timeOfFrame) {
    objectEntriesAt(set, fixedAfter, ft.second, entries);
    touchingPairs(set, entries, pairs);
    runPairFrames += static_cast<long long>(pairs.size());
    for (const auto& p : pairs) {
      if (recordedPairsOfFrame[ft.first].count(p)) continue;
      if (!framesOfNewPair.count(p)) firstFrameOfNewPair[p] = ft.first;
      framesOfNewPair[p]++;
    }
  }
  int neverInRecording = 0;
  for (const auto& pf : framesOfNewPair) neverInRecording += !recordedPairs.count(pf.first);
  printf("touching: %lld pair-frames in the run; pairs touching at a frame where the recording's did not: %zu (%d of them never touch in the recording)\n",
         runPairFrames, framesOfNewPair.size(), neverInRecording);
  int shown = 0;
  for (const auto& pf : framesOfNewPair) {
    if (shown++ >= 8) break;
    printf("  tracks %d and %d: %d frames, first at frame %d%s\n", pf.first.first, pf.first.second, pf.second,
           firstFrameOfNewPair[pf.first], recordedPairs.count(pf.first) ? " (they touch at other frames of the recording)" : "");
  }
  if (pathsOut && !writePaths(pathsOut, set)) return 1;
  if (strcmp(files[1], "-") == 0) return 0;
  return writeObjects(files[1], set) ? 0 : 1;
}
