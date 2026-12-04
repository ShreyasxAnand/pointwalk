"""Step 11: start points for the trainer, on the host.

    python experiments/gsplat/thin_points.py <cloud.bin> <cloud_seen.bin> <out.bin> [--cell 0.05]
        [--frames <cloud_frames.bin> --seen-cameras <cloud_seen_cameras.bin> --tracks <tracks.npz>]

Reads a point-cloud file (pointcloud.h: PWSCENE1, int n, n x 3 float32
positions, n x 3 uint8 colours) and its seen file (seenfile.h: PWSEEN01,
int n, n bytes). Keeps the seen dots, puts them on a grid of CELL metres
(cell = floor(position / CELL) on each axis, world frame), and writes one dot
per occupied cell: the mean position and the mean colour (rounded) of the
seen dots in it. Output: a point-cloud file in the same layout.
--cell changes the cell size (default CELL).

With --frames, --seen-cameras and --tracks (step 11, depth loss): also, for each
photo (frame, camera), the cells holding a seen dot of that frame which that
camera sees (bit camera - 1 of the dot's seen-cameras byte), sorted, saved as
tracks.npz: frame[k], camera[k], and cells[offset[k]:offset[k + 1]].
Input files (merge_drive --frames / --seen-cameras): label, int n, then n
uint16 frame numbers (PWFRAME1) or n camera-bit bytes (PWSEECA1).
"""

import argparse
import sys

import numpy as np

CELL = 0.15   # metres, set by the user (2026-11-28); run 1b and 1c use 0.05 (--cell)
NUM_CAMERAS = 5   # Waymo cameras 1 to 5: bits 0 to 4


def read_cloud(path):
    raw = np.fromfile(path, dtype=np.uint8)
    if bytes(raw[:8]) != b"PWSCENE1":
        sys.exit(f"{path}: not a point-cloud file")
    n = int(raw[8:12].view(np.int32)[0])
    if raw.size != 12 + 15 * n:
        sys.exit(f"{path}: {raw.size} bytes, {n} dots need {12 + 15 * n}")
    pts = raw[12:12 + 12 * n].view(np.float32).reshape(n, 3)
    colors = raw[12 + 12 * n:].reshape(n, 3)
    return pts, colors


def read_seen(path, n):
    raw = np.fromfile(path, dtype=np.uint8)
    if bytes(raw[:8]) != b"PWSEEN01":
        sys.exit(f"{path}: not a seen file")
    m = int(raw[8:12].view(np.int32)[0])
    if m != n or raw.size != 12 + n:
        sys.exit(f"{path}: {m} dots, the cloud has {n}")
    return raw[12:] == 1


def read_per_dot(path, label, dtype, n):
    raw = np.fromfile(path, dtype=np.uint8)
    if bytes(raw[:8]) != label:
        sys.exit(f"{path}: not a {label.decode()} file")
    m = int(raw[8:12].view(np.int32)[0])
    if m != n or raw.size != 12 + n * np.dtype(dtype).itemsize:
        sys.exit(f"{path}: {m} dots, the cloud has {n}")
    return raw[12:].view(dtype)


def photo_tracks(cell, frame, bits):
    """{(frame, camera): sorted unique cells} for dots whose camera bit (camera - 1) is set."""
    out = {}
    for c in range(1, NUM_CAMERAS + 1):
        has = (bits >> (c - 1)) & 1 == 1
        key = frame[has].astype(np.int64) * (int(cell.max()) + 1) + cell[has]
        key = np.unique(key)                       # sorted: by frame, then cell
        f = key // (int(cell.max()) + 1)
        k = key % (int(cell.max()) + 1)
        frames, starts = np.unique(f, return_index=True)
        ends = np.append(starts[1:], len(f))
        for fr, a, b in zip(frames, starts, ends):
            out[(int(fr), c)] = k[a:b]
    return out


def write_cloud(path, pts, colors):
    with open(path, "wb") as f:
        f.write(b"PWSCENE1")
        f.write(np.int32(len(pts)).tobytes())
        f.write(np.ascontiguousarray(pts, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(colors, dtype=np.uint8).tobytes())


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("cloud")
    ap.add_argument("seen")
    ap.add_argument("out")
    ap.add_argument("--cell", type=float, default=CELL)
    ap.add_argument("--frames")
    ap.add_argument("--seen-cameras")
    ap.add_argument("--tracks")
    a = ap.parse_args()
    if (a.frames is None) != (a.tracks is None) or (a.seen_cameras is None) != (a.tracks is None):
        sys.exit("--frames, --seen-cameras and --tracks go together")
    pts, colors = read_cloud(a.cloud)
    seen = read_seen(a.seen, len(pts))
    p = pts[seen].astype(np.float64)
    c = colors[seen].astype(np.float64)
    cell = np.floor(p / a.cell).astype(np.int64)
    _, which, count = np.unique(cell, axis=0, return_inverse=True, return_counts=True)
    which = which.ravel()
    k = len(count)
    mean_p = np.stack([np.bincount(which, p[:, ax], k) for ax in range(3)], axis=1) / count[:, None]
    mean_c = np.stack([np.bincount(which, c[:, ax], k) for ax in range(3)], axis=1) / count[:, None]
    write_cloud(a.out, mean_p.astype(np.float32), np.clip(np.rint(mean_c), 0, 255).astype(np.uint8))
    print(f"{len(pts)} dots, {int(seen.sum())} seen -> {k} cells of {a.cell} m "
          f"(dots per cell: median {int(np.median(count))}, max {int(count.max())}) -> saved {a.out}")
    if a.tracks:
        frame = read_per_dot(a.frames, b"PWFRAME1", np.uint16, len(pts))[seen]
        bits = read_per_dot(a.seen_cameras, b"PWSEECA1", np.uint8, len(pts))[seen]
        if np.any(bits == 0):
            sys.exit("a seen dot has no camera bit: the seen and seen-cameras files disagree")
        tracks = photo_tracks(which, frame, bits)
        keys = sorted(tracks)
        sizes = np.array([len(tracks[q]) for q in keys])
        np.savez(a.tracks, frame=np.array([q[0] for q in keys]), camera=np.array([q[1] for q in keys]),
                 offset=np.concatenate([[0], np.cumsum(sizes)]), cells=np.concatenate([tracks[q] for q in keys]))
        print(f"tracks: {len(keys)} photos, cells per photo median {int(np.median(sizes))}, "
              f"min {sizes.min()}, max {sizes.max()} -> saved {a.tracks}")


if __name__ == "__main__":
    main()
