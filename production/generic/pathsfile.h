#ifndef POINTWALK_GENERIC_PATHSFILE_H
#define POINTWALK_GENERIC_PATHSFILE_H

// Paths file, text: "PWPATHS1 numTracks", then per track "numEntries" and one line per entry:
// frame, time (s), the 9 numbers of R row by row, the 3 of t. The paths of an objects file without its dots.

#include <cstdio>
#include <cstring>   // strcmp
#include <vector>
#include "objectfile.h"   // ObjectSet, PathEntry

// Write every track's entries. Prints path and reason on failure.
inline bool writePaths(const char* path, const ObjectSet& set) {
  FILE* f = fopen(path, "w");
  if (!f) {
    fprintf(stderr, "%s: cannot open for writing\n", path);
    return false;
  }
  fprintf(f, "PWPATHS1 %zu\n", set.tracks.size());
  for (const ObjectTrack& track : set.tracks) {
    fprintf(f, "%zu\n", track.entries.size());
    for (const PathEntry& e : track.entries) {
      fprintf(f, "%d %.17g", e.frame, e.time);
      for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) fprintf(f, " %.9g", e.boxToWorld.R[i][j]);
      for (int i = 0; i < 3; i++) fprintf(f, " %.9g", e.boxToWorld.t[i]);
      fprintf(f, "\n");
    }
  }
  const bool ok = fclose(f) == 0;
  if (!ok) fprintf(stderr, "%s: write failed\n", path);
  return ok;
}

// Read one entry list per track. The track count is the file's. Prints path and reason on failure.
inline bool readPaths(const char* path, std::vector<std::vector<PathEntry>>& entriesOfTrack) {
  entriesOfTrack.clear();
  FILE* f = fopen(path, "r");
  if (!f) {
    fprintf(stderr, "%s: cannot open for reading\n", path);
    return false;
  }
  char label[16] = "";
  long long numTracks = -1;
  bool ok = fscanf(f, "%15s %lld", label, &numTracks) == 2 && strcmp(label, "PWPATHS1") == 0 && numTracks >= 0;
  for (long long k = 0; ok && k < numTracks; k++) {
    long long numEntries = -1;
    ok = fscanf(f, "%lld", &numEntries) == 1 && numEntries >= 0;
    std::vector<PathEntry> entries;
    for (long long n = 0; ok && n < numEntries; n++) {
      PathEntry e = PathEntry();
      ok = fscanf(f, "%d %lf", &e.frame, &e.time) == 2;
      for (int i = 0; ok && i < 3; i++)
        for (int j = 0; ok && j < 3; j++) ok = fscanf(f, "%f", &e.boxToWorld.R[i][j]) == 1;
      for (int i = 0; ok && i < 3; i++) ok = fscanf(f, "%f", &e.boxToWorld.t[i]) == 1;
      if (ok && n > 0 && !(e.time > entries.back().time)) ok = false;   // entries must be in time order
      if (ok) entries.push_back(e);
    }
    if (ok) entriesOfTrack.push_back(entries);
  }
  fclose(f);
  if (!ok) {
    fprintf(stderr, "%s: not a paths file, or cut short\n", path);
    entriesOfTrack.clear();
  }
  return ok;
}

#endif
