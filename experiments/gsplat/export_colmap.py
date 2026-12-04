"""Step 11: write the trainer's input (COLMAP layout) from export_cameras' output.

    python experiments/gsplat/export_colmap.py <converted folder> <start points.bin> <export folder>
        [--tracks tracks.npz] [--holdout A-B]

<export folder>/cameras_export.txt must already exist (export_cameras). Writes:
  images/frameFFFF_cameraC.png   every photo, lens distortion removed, full size,
                                 same fx fy cx cy (pinhole)
  masks/frameFFFF_cameraC.png    255: use the pixel; 0: a moving object (box outline,
                                 0.5 m margin) or no source pixel after undistortion
  sparse/0/cameras.bin           one PINHOLE camera per Waymo camera (id = Waymo name)
  sparse/0/images.bin            one image per photo (id 1.. in name order):
                                 world -> camera rotation (quaternion) and shift
  sparse/0/points3D.bin          the start points with their colours, no tracks

--tracks (step 11, the trainer's depth loss): each photo also lists the start
points its own frame's lidar saw through that camera (thin_points --tracks):
those in front of the camera (z > MIN_DEPTH) and inside the photo, at most
TRACK_CAP per photo, sampled evenly (sample_evenly), as COLMAP 2D observations
(pixel of the start point, pinhole) in images.bin, and the matching tracks in
points3D.bin.

Undistortion: output pixel (col, row) has its centre at (col + 0.5, row + 0.5)
(Pointwalk's convention, as in cameraToPixel); its colour is read, bilinear,
from where distortPixel's formula (OpenCV's radial-tangential model, Waymo's
k1 k2 p1 p2 k3) puts that point in the original photo.
Needs numpy and OpenCV (the gsplat312 environment).

--holdout A-B: the photos of frames A to B (all cameras) are held out: their
images, masks and lists are written, but they are left out of images.bin (and
the tracks), so the trainer never sees them. They are listed in holdout.txt.
"""

import os
import struct
import sys
from multiprocessing import Pool

import cv2
import numpy as np

PHOTO_HEADER = 196   # bytes before the pixels in a converted photo (DATA_FORMAT.md)
TRACK_CAP = 20000    # observations per photo, set by the user (2026-11-29)
MIN_DEPTH = 0.1      # metres, as cameraMinDepth


def sample_evenly(items, cap):
    """At most cap items, in order: item floor(i * n / cap) for i = 0 .. cap - 1."""
    n = len(items)
    if n <= cap:
        return items
    return items[(np.arange(cap) * n) // cap]


def observations(photos, pts, tracks_path):
    """Per photo: (pixels n x 2, start-point indices n), from thin_points' tracks."""
    t = np.load(tracks_path)
    # Read each array once: every t[...] reads the whole array from the file again.
    frames, cameras, offset, all_cells = t["frame"], t["camera"], t["offset"], t["cells"]
    lists = {(int(f), int(c)): all_cells[offset[k]:offset[k + 1]]
             for k, (f, c) in enumerate(zip(frames, cameras))}
    out, kept, before = [], [], []
    for p in photos:
        cells = lists.get((p["frame"], p["camera"]), np.zeros(0, np.int64))
        X = (pts[cells].astype(np.float64) - p["t"]) @ p["R"]     # world -> camera: R^T (X - t)
        with np.errstate(divide="ignore", invalid="ignore"):
            u = p["fx"] * X[:, 0] / X[:, 2] + p["cx"]
            v = p["fy"] * X[:, 1] / X[:, 2] + p["cy"]
        ok = (X[:, 2] > MIN_DEPTH) & (u >= 0) & (u < p["width"]) & (v >= 0) & (v < p["height"])
        idx = sample_evenly(np.flatnonzero(ok), TRACK_CAP)
        out.append((np.stack([u[idx], v[idx]], 1), cells[idx]))
        before.append(len(cells))
        kept.append(len(idx))
    return out, np.array(before), np.array(kept)


def read_export(path):
    photos, outlines, samples = [], {}, []
    with open(path) as f:
        for line in f:
            w = line.split()
            if w[0] == "P":
                v = [float(x) for x in w[1:]]
                photos.append(dict(index=int(v[0]), frame=int(v[1]), camera=int(v[2]), width=int(v[3]),
                                   height=int(v[4]), fx=v[5], fy=v[6], cx=v[7], cy=v[8],
                                   lens=v[9:14], R=np.array(v[14:23]).reshape(3, 3), t=np.array(v[23:26])))
            elif w[0] == "M":
                n = int(w[3])
                outlines.setdefault(int(w[1]), []).append(np.array(w[4:4 + 2 * n], float).reshape(n, 2))
            elif w[0] == "S":
                pass   # check samples: read by check_export.py, not needed here
    return photos, outlines, samples


def name_of(p):
    return f"frame{p['frame']:04d}_camera{p['camera']}"


def source_map(p):
    """For each output pixel centre, where it is in the original photo (cv2.remap coordinates)."""
    W, H = p["width"], p["height"]
    k1, k2, p1, p2, k3 = p["lens"]
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    x = (u - p["cx"]) / p["fx"]
    y = (v - p["cy"]) / p["fy"]
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    ud = p["fx"] * xd + p["cx"]
    vd = p["fy"] * yd + p["cy"]
    # cv2.remap puts pixel centres on whole numbers: subtract the half pixel.
    mx, my = (ud - 0.5).astype(np.float32), (vd - 0.5).astype(np.float32)
    valid = (mx >= 0) & (mx <= W - 1) & (my >= 0) & (my <= H - 1)
    return mx, my, valid


_maps = {}


def export_one(job):
    folder, out, p, outlines = job
    key = p["camera"]
    if key not in _maps:
        _maps[key] = source_map(p)
    mx, my, valid = _maps[key]
    W, H = p["width"], p["height"]
    path = os.path.join(folder, "camera", name_of(p) + ".bin")
    raw = np.fromfile(path, dtype=np.uint8)
    if bytes(raw[:8]) != b"PWPHOTO1" or raw.size != PHOTO_HEADER + W * H * 3:
        raise SystemExit(f"{path}: not a {W} x {H} converted photo")
    rgb = raw[PHOTO_HEADER:].reshape(H, W, 3)
    undistorted = cv2.remap(rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    cv2.imwrite(os.path.join(out, "images", name_of(p) + ".png"), undistorted[:, :, ::-1])
    mask = np.where(valid, 255, 0).astype(np.uint8)
    masked_objects = 0
    for poly in outlines:
        poly = np.clip(poly, -4 * W, 5 * W)
        hull = cv2.convexHull(np.round(poly).astype(np.int32))
        before = int((mask == 0).sum())
        cv2.fillConvexPoly(mask, hull, 0)
        masked_objects += int((mask == 0).sum()) > before
    cv2.imwrite(os.path.join(out, "masks", name_of(p) + ".png"), mask)
    return int(valid.size - valid.sum()), int((mask == 0).sum()), masked_objects


def rotation_to_quaternion(R):
    """Unit quaternion (w, x, y, z) of a rotation matrix (Hamilton, as COLMAP)."""
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def write_colmap(sparse, photos, pts, colors, obs=None):
    """COLMAP binary model (cameras.bin, images.bin, points3D.bin), layout from COLMAP's documentation.
    obs: per photo (pixels, start-point indices), or None for no 2D observations."""
    cams = {}
    for p in photos:
        cams.setdefault(p["camera"], p)
    with open(os.path.join(sparse, "cameras.bin"), "wb") as f:
        f.write(struct.pack("<Q", len(cams)))
        for cid in sorted(cams):
            p = cams[cid]
            f.write(struct.pack("<iiQQ", cid, 1, p["width"], p["height"]))   # model 1: PINHOLE
            f.write(struct.pack("<4d", p["fx"], p["fy"], p["cx"], p["cy"]))
    with open(os.path.join(sparse, "images.bin"), "wb") as f:
        f.write(struct.pack("<Q", len(photos)))
        for i, p in enumerate(photos):
            Rwc = p["R"].T                     # world -> camera
            twc = -Rwc @ p["t"]
            # Re-orthonormalise the float rotation before the quaternion (SVD, nearest rotation).
            U, _, Vt = np.linalg.svd(Rwc)
            q = rotation_to_quaternion(U @ Vt)
            f.write(struct.pack("<i4d3di", i + 1, *q, *twc, p["camera"]))
            f.write((name_of(p) + ".png").encode() + b"\0")
            if obs is None:
                f.write(struct.pack("<Q", 0))      # no 2D points
                continue
            uv, idx = obs[i]
            rec = np.zeros(len(idx), dtype=[("x", "<f8"), ("y", "<f8"), ("id", "<i8")])
            rec["x"], rec["y"], rec["id"] = uv[:, 0], uv[:, 1], idx + 1
            f.write(struct.pack("<Q", len(idx)))
            f.write(rec.tobytes())
    # Tracks: for each start point, the (image id, index of its 2D point in that image) pairs.
    if obs is not None and len(obs):
        point = np.concatenate([idx for _, idx in obs]).astype(np.int64)
        image = np.concatenate([np.full(len(idx), i + 1, np.int32) for i, (_, idx) in enumerate(obs)])
        index = np.concatenate([np.arange(len(idx), dtype=np.int32) for _, idx in obs])
        order = np.argsort(point, kind="stable")          # grouped by point, images in order
        pairs = np.stack([image[order], index[order]], 1).astype("<i4")
        start = np.concatenate([[0], np.cumsum(np.bincount(point, minlength=len(pts)))])
    else:
        pairs, start = np.zeros((0, 2), "<i4"), np.zeros(len(pts) + 1, np.int64)
    with open(os.path.join(sparse, "points3D.bin"), "wb") as f:
        f.write(struct.pack("<Q", len(pts)))
        for i in range(len(pts)):
            a, b = start[i], start[i + 1]
            f.write(struct.pack("<Q3d3BdQ", i + 1, *map(float, pts[i]), *map(int, colors[i]), 0.0, int(b - a)))
            if b > a:
                f.write(pairs[a:b].tobytes())


def read_cloud(path):
    raw = np.fromfile(path, dtype=np.uint8)
    if bytes(raw[:8]) != b"PWSCENE1":
        raise SystemExit(f"{path}: not a point-cloud file")
    n = int(raw[8:12].view(np.int32)[0])
    return raw[12:12 + 12 * n].view(np.float32).reshape(n, 3), raw[12 + 12 * n:].reshape(n, 3)


def main():
    args = sys.argv[1:]
    tracks = None
    holdout = None
    while len(args) > 3 and args[-2] in ("--tracks", "--holdout"):
        if args[-2] == "--tracks":
            tracks = args[-1]
        else:
            a, b = (int(x) for x in args[-1].split("-"))
            holdout = (a, b)
        args = args[:-2]
    if len(args) != 3:
        raise SystemExit(__doc__)
    folder, start_points, out = args
    photos, outlines, samples = read_export(os.path.join(out, "cameras_export.txt"))
    for d in ("images", "masks", os.path.join("sparse", "0")):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    pts, colors = read_cloud(start_points)
    obs = None
    if tracks:
        obs, before, kept = observations(photos, pts, tracks)
        print(f"depth observations: per photo before the cap median {int(np.median(before))} "
              f"(min {before.min()}, max {before.max()}); kept median {int(np.median(kept))} "
              f"(min {kept.min()}, max {kept.max()}, cap {TRACK_CAP}); total {kept.sum()}")
    train = list(range(len(photos)))
    if holdout:
        held = [i for i, p in enumerate(photos) if holdout[0] <= p["frame"] <= holdout[1]]
        train = [i for i in train if i not in set(held)]
        with open(os.path.join(out, "holdout.txt"), "w") as f:
            f.write("".join(name_of(photos[i]) + "\n" for i in held))
        print(f"held out: frames {holdout[0]}-{holdout[1]}, {len(held)} photos (holdout.txt); {len(train)} for training")
    write_colmap(os.path.join(out, "sparse", "0"), [photos[i] for i in train], pts, colors,
                 None if obs is None else [obs[i] for i in train])
    jobs = [(folder, out, p, outlines.get(p["index"], [])) for p in photos]
    with Pool(8) as pool:
        stats = pool.map(export_one, jobs, chunksize=8)
    no_source = [s[0] for s in stats]
    masked = np.array([s[1] for s in stats], float) / np.array([p["width"] * p["height"] for p in photos])
    print(f"{len(photos)} photos -> {out}/images, masks; {len(pts)} start points; "
          f"{sum(1 for s in stats if s[2])} photos with a moving-object mask")
    print(f"pixels without a source after undistortion per photo: {min(no_source)} to {max(no_source)}; "
          f"masked share per photo: median {np.median(masked):.3f}, max {masked.max():.3f}")


if __name__ == "__main__":
    main()
