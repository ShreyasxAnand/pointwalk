#ifndef POINTWALK_GENERIC_SEENFILE_H
#define POINTWALK_GENERIC_SEENFILE_H

// Step 11: the "seen" file, one byte per dot of a point-cloud file, same order.
// Kept separate so the point-cloud file layout does not change.
//   8 bytes  the letters PWSEEN01
//   4 bytes  int, the number of dots (equal to the point-cloud file's count)
//   n bytes  1: a photo of the dot's own frame sees it (the colouring test); 0: none does
// Host only.

#include <cstdio>
#include <vector>

const char seenFileLabel[] = "PWSEEN01";
const size_t seenFileLabelBytes = sizeof(seenFileLabel) - 1;   // 8, without the '\0'

// Write seen (0 or 1 per dot) to path. false, with a message, on any problem.
inline bool writeSeenFile(const char* path, const std::vector<unsigned char>& seen) {
  if (seen.size() > 0x7fffffff) {
    fprintf(stderr, "%s: %zu dots, more than the file's count can hold\n", path, seen.size());
    return false;
  }
  FILE* f = fopen(path, "wb");
  if (!f) {
    fprintf(stderr, "%s: cannot open for writing\n", path);
    return false;
  }
  const int n = static_cast<int>(seen.size());
  bool ok = fwrite(seenFileLabel, 1, seenFileLabelBytes, f) == seenFileLabelBytes
         && fwrite(&n, sizeof(int), 1, f) == 1
         && fwrite(seen.data(), 1, seen.size(), f) == seen.size();
  ok = (fclose(f) == 0) && ok;
  if (!ok) fprintf(stderr, "%s: write failed\n", path);
  return ok;
}

// Step 11, depth loss: two more per-dot files, same header shape (8-byte label,
// int n, then n values), so the seen file and the cloud stay as they are.
//   PWFRAME1: n unsigned shorts, the frame each dot came from.
//   PWSEECA1: n bytes, bit (camera - 1) set if Waymo camera `camera` (1 to 5)
//             of the dot's own frame sees it (the colouring test).
const char framesFileLabel[] = "PWFRAME1";
const char seenCamerasFileLabel[] = "PWSEECA1";

// Write n values of elementBytes each after the label and count. false, with a message, on any problem.
inline bool writePerDotFile(const char* path, const char* label, const void* values, size_t n,
                            size_t elementBytes) {
  if (n > 0x7fffffff) {
    fprintf(stderr, "%s: %zu dots, more than the file's count can hold\n", path, n);
    return false;
  }
  FILE* f = fopen(path, "wb");
  if (!f) {
    fprintf(stderr, "%s: cannot open for writing\n", path);
    return false;
  }
  const int count = static_cast<int>(n);
  bool ok = fwrite(label, 1, 8, f) == 8
         && fwrite(&count, sizeof(int), 1, f) == 1
         && fwrite(values, elementBytes, n, f) == n;
  ok = (fclose(f) == 0) && ok;
  if (!ok) fprintf(stderr, "%s: write failed\n", path);
  return ok;
}

#endif
