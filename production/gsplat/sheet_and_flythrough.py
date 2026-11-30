"""Three-view sheet of a held-out photo and a fly-through video (gsplat public rasterization only).

    python sheet_and_flythrough.py sheet <export folder> <photo name> <out.png> <label>=<run folder>[=<ckpt>] ...
        views: the photo's own camera; the same camera 2 m to its left (along its
        own -x axis); 2 m up (world up is -y in our frame). One column per run,
        the held-out photo first. Runs trained with --no-normalize-world-space.
    python sheet_and_flythrough.py video <export folder> <run folder> <out.mp4> [ckpt]
        the front camera's own path (camera 1 of every frame), shifted 1 m to its
        left, half size, 10 frames per second.
"""

import os
import sys

import cv2
import imageio.v2 as imageio
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_views as rv   # read_photos, render (identity map: normalization off)

IDENTITY = (1.0, np.eye(3), np.zeros(3))


def load(run, ckpt):
    import torch
    s = torch.load(os.path.join(run, "ckpts", ckpt), map_location="cuda", weights_only=False)["splats"]
    return dict(means=s["means"], quats=s["quats"], scales=torch.exp(s["scales"]),
                opacities=torch.sigmoid(s["opacities"]), colors=torch.cat([s["sh0"], s["shN"]], 1))


def shifted(c2w, left=0.0, up=0.0):
    out = c2w.copy()
    out[:3, 3] = c2w[:3, 3] - left * c2w[:3, 0] + up * np.array([0.0, -1.0, 0.0])
    return out


def sheet(export, name, out, runs):
    photos = rv.read_photos(export)
    p = photos[name]
    views = [("camera", p["c2w"]), ("2 m left", shifted(p["c2w"], left=2.0)), ("2 m up", shifted(p["c2w"], up=2.0))]
    TW = 640
    fit = lambda im: cv2.resize(im, (TW, int(im.shape[0] * TW / im.shape[1])), interpolation=cv2.INTER_AREA)
    photo = fit(cv2.imread(os.path.join(export, "images", name + ".png")))
    cols = [[rv.label(photo, f"held-out photo {name}")] +
            [rv.label(np.zeros_like(photo), "(no photo)") for _ in views[1:]]]
    for spec in runs:
        parts = spec.split("=")
        lab, run = parts[0], parts[1]
        ckpt = parts[2] if len(parts) > 2 else "ckpt_29999_rank0.pt"
        sp = load(run, ckpt)
        col = []
        for vname, c2w in views:
            img = rv.render(sp, c2w, p["K"], p["W"], p["H"], IDENTITY)[:, :, ::-1]
            col.append(rv.label(fit(img), f"{lab}: {vname}"))
        cols.append(col)
    rows = [np.concatenate([c[r] for c in cols], 1) for r in range(len(views))]
    cv2.imwrite(out, np.concatenate(rows, 0))
    print(f"saved {out}")


def video(export, run, out, ckpt):
    photos = rv.read_photos(export)
    front = [photos[k] for k in sorted(photos) if k.endswith("camera1")]
    sp = load(run, ckpt)
    p0 = front[0]
    K = p0["K"].copy()
    K[:2] *= 0.5
    W, H = p0["W"] // 2, p0["H"] // 2
    with imageio.get_writer(out, fps=10, codec="libx264", quality=8) as w:
        for p in front:
            w.append_data(rv.render(sp, shifted(p["c2w"], left=1.0), K, W, H, IDENTITY))
    print(f"saved {out}: {len(front)} frames, {W} x {H}, 10 fps")


if __name__ == "__main__":
    if sys.argv[1] == "sheet":
        sheet(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
    elif sys.argv[1] == "video":
        video(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else "ckpt_29999_rank0.pt")
    else:
        raise SystemExit(__doc__)
