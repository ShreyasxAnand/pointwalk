// CPU test: writePaths and readPaths (generic/pathsfile.h): what is written is read back exactly.

#include <cstdio>
#include <vector>
#include "../generic/pathsfile.h"

int failures = 0;   // how many checks have failed so far

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) failures++;
}

int main() {
  ObjectSet set;
  set.tracks.resize(3);
  for (int k = 0; k < 3; k++) {
    if (k == 1) continue;   // a track with no entries
    for (int n = 0; n < 4 + k; n++) {
      PathEntry e = PathEntry();
      e.frame = 10 * k + n;
      e.time = 0.1 * n + 1.0 / 3.0;
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) e.boxToWorld.R[i][j] = 0.1234567f * (i + 1) - 0.7654321f * j + k;
        e.boxToWorld.t[i] = 1234.5678f * (i + 1) + 0.001f * n;
      }
      set.tracks[k].entries.push_back(e);
    }
  }
  const char* path = "build/tests/test_pathsfile.txt";
  report("a1. writePaths returns true", writePaths(path, set));
  std::vector<std::vector<PathEntry>> back;
  report("a2. readPaths returns true", readPaths(path, back));
  report("a3. one list per track", back.size() == 3);
  bool same = back.size() == 3;
  for (int k = 0; same && k < 3; k++) {
    same = back[k].size() == set.tracks[k].entries.size();
    for (size_t n = 0; same && n < back[k].size(); n++) {
      const PathEntry& a = back[k][n];
      const PathEntry& b = set.tracks[k].entries[n];
      same = a.frame == b.frame && a.time == b.time;
      for (int i = 0; same && i < 3; i++) {
        for (int j = 0; same && j < 3; j++) same = a.boxToWorld.R[i][j] == b.boxToWorld.R[i][j];
        same = same && a.boxToWorld.t[i] == b.boxToWorld.t[i];
      }
    }
  }
  report("a4. every frame, time, rotation and centre comes back bit for bit", same);

  report("b1. a missing file: false, nothing read", !readPaths("build/tests/no_such_paths_file.txt", back) && back.empty());
  FILE* f = fopen(path, "w");
  fprintf(f, "PWPATHS1 2\n1\n0 0.0 1 0 0 0 1 0 0 0 1 5 6 7\n3\n0 0.0 1 0 0\n");
  fclose(f);
  report("b2. a file cut short: false, nothing read", !readPaths(path, back) && back.empty());
  f = fopen(path, "w");
  fprintf(f, "PWPATHS1 1\n2\n0 0.5 1 0 0 0 1 0 0 0 1 5 6 7\n1 0.5 1 0 0 0 1 0 0 0 1 5 6 7\n");
  fclose(f);
  report("b3. entries not in time order: false", !readPaths(path, back));

  printf("\n%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
