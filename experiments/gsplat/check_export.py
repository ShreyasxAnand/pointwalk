"""Step 11 export check: the exported COLMAP files against our own cameraToPixel.

    python experiments/gsplat/check_export.py <export folder>

Reads <export folder>/sparse/0 with pycolmap's SceneManager (the reader the
trainer uses) and the "S photo point u v" lines of cameras_export.txt (our pixel
from cameraToPixel, through the photo's pose and the camera mount). For each
sample: the start point as the trainer reads it (points3D, id = point + 1),
through the exported rotation, shift and pinhole numbers of that image
(id = photo + 1), against our pixel. Pass limit set by the user: every sample
within 0.5 px. Also checks the start points' positions and colours against
our start-point file, if given as a second argument.
"""

import os
import sys

import numpy as np
import pycolmap

LIMIT = 0.5   # pixels, set by the user (2026-11-28)


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    out = sys.argv[1]
    m = pycolmap.SceneManager(os.path.join(out, "sparse", "0"))
    m.load_cameras()
    m.load_images()
    m.load_points3D()
    ids = np.asarray(m.point3D_ids).astype(np.int64)   # SceneManager gives them as floats
    xyz = np.zeros((ids.max() + 1, 3))
    xyz[ids] = m.points3D
    if len(sys.argv) == 3:
        raw = np.fromfile(sys.argv[2], dtype=np.uint8)
        n = int(raw[8:12].view(np.int32)[0])
        ours = raw[12:12 + 12 * n].view(np.float32).reshape(n, 3)
        colours = raw[12 + 12 * n:].reshape(n, 3)
        rgb = np.zeros((ids.max() + 1, 3), np.uint8)
        rgb[ids] = m.point3D_colors
        print(f"start points: {len(ids)} read back, ours {n}; largest position difference "
              f"{np.abs(xyz[1:n + 1] - ours).max():.3g} m; colours equal: {bool((rgb[1:n + 1] == colours).all())}")

    samples = np.loadtxt((l for l in open(os.path.join(out, "cameras_export.txt")) if l.startswith("S")),
                         usecols=(1, 2, 3, 4))
    photo = samples[:, 0].astype(int)
    point = samples[:, 1].astype(int)
    du = np.empty(len(samples))
    dv = np.empty(len(samples))
    names = {}
    for line in open(os.path.join(out, "cameras_export.txt")):
        if line.startswith("P"):
            v = line.split()
            names[int(v[1])] = f"frame{int(v[2]):04d}_camera{int(v[3])}.png"
    keep = np.array([names[p] in m.name_to_image_id for p in photo])   # held-out photos are not in images.bin
    photo, point, samples = photo[keep], point[keep], samples[keep]
    du = np.empty(len(samples))
    dv = np.empty(len(samples))
    for p in np.unique(photo):
        rows = photo == p
        img = m.images[m.name_to_image_id[names[p]]]
        cam = m.cameras[img.camera_id]
        X = xyz[point[rows] + 1] @ img.R().T + img.tvec
        u = cam.fx * X[:, 0] / X[:, 2] + cam.cx
        v = cam.fy * X[:, 1] / X[:, 2] + cam.cy
        du[rows] = u - samples[rows, 2]
        dv[rows] = v - samples[rows, 3]
    d = np.hypot(du, dv)
    worst = int(np.argmax(d))
    print(f"{len(samples)} samples in {len(np.unique(photo))} photos: |difference| median {np.median(d):.5f} px, "
          f"99.9% {np.quantile(d, 0.999):.5f} px, largest {d.max():.5f} px (photo {photo[worst]}, point {point[worst]})")
    print(f"signed median: du {np.median(du):+.5f} px, dv {np.median(dv):+.5f} px")
    ok = d.max() <= LIMIT
    print(f"{'PASS' if ok else 'FAIL'}: largest {d.max():.5f} px, limit {LIMIT} px")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
