"""Step 11: render trained checkpoints from cameras given in OUR world frame.

Each checkpoint is in the trainer's normalized frame; a similarity map
x_trainer = s R x_world + t (world_to_trainer_frame*.npz) takes our world
(Pointwalk axes, frame 0 origin) into it. Rendering uses gsplat's public
`rasterization` (no trainer code). Needs the gsplat312 environment.

    python render_views.py check <export folder> <run folder> <map.npz> [photo names...]
        render held-out photos and compare with the trainer's own render
        (renders/val_step29999_NNNN.png, right half): PSNR between the two.
    python render_views.py views <export folder> <start points.bin> <out.png> <label>=<run folder>=<map.npz> ...
        three viewpoints, one column per run: a training photo's camera (the
        photo itself in the first column), 5 m above the road and 30 m above
        the scene (middle of the drive, the front camera's heading, 30 and 60
        degrees down). Each run's held-out scores from stats/val_step29999.json.
        Full-size renders go next to out.png in <out>_tiles/.
        A run's header uses stats/pointwalk_eval.json (from "evaluate") if present.
    python render_views.py filter <run folder> <map.npz> <out run folder> lidar <start points.bin> <max metres>
    python render_views.py filter <run folder> <map.npz> <out run folder> size <max metres>
        keep the Gaussians whose centre is within <max metres> of the nearest
        start point (lidar), or whose largest sigma (stored scale) is at most
        <max metres> (size); distances and sizes in our world's metres.
        Writes <out run folder>/ckpts/ckpt_29999_rank0.pt (same layout).
    python render_views.py evaluate <export folder> <run folder> <map.npz>
        PSNR on the held-out photos (every 8th in name order): our render vs
        the exported photo, mean of per-photo PSNR on 0..1 values. Writes
        <run folder>/stats/pointwalk_eval.json.
"""

import json
import os
import sys

import cv2
import numpy as np
import torch
from gsplat import rasterization


def load_splats(run):
    s = torch.load(os.path.join(run, "ckpts", "ckpt_29999_rank0.pt"), map_location="cuda", weights_only=False)["splats"]
    return dict(means=s["means"], quats=s["quats"], scales=torch.exp(s["scales"]),
                opacities=torch.sigmoid(s["opacities"]), colors=torch.cat([s["sh0"], s["shN"]], 1))


def load_map(path):
    m = np.load(path)
    return float(m["s"]), m["R"], m["t"]


def render(splats, cam_to_world, K, W, H, wmap):
    """cam_to_world: 4x4 in our world, camera x right, y down, z forward."""
    s, R, t = wmap
    c2w = np.eye(4)
    c2w[:3, :3] = R @ cam_to_world[:3, :3]
    c2w[:3, 3] = s * R @ cam_to_world[:3, 3] + t
    viewmat = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device="cuda")[None]
    Kt = torch.tensor(K, dtype=torch.float32, device="cuda")[None]
    img, _, _ = rasterization(splats["means"], splats["quats"], splats["scales"], splats["opacities"],
                              splats["colors"], viewmat, Kt, W, H, sh_degree=3)
    return (img[0].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)


def read_photos(export):
    photos = {}
    for line in open(os.path.join(export, "cameras_export.txt")):
        if not line.startswith("P"):
            continue
        v = line.split()
        name = f"frame{int(v[2]):04d}_camera{int(v[3])}"
        c2w = np.eye(4)
        c2w[:3, :3] = np.array(v[15:24], float).reshape(3, 3)
        c2w[:3, 3] = np.array(v[24:27], float)
        W, H = int(v[4]), int(v[5])
        fx, fy, cx, cy = (float(x) for x in v[6:10])
        photos[name] = dict(c2w=c2w, K=np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), W=W, H=H)
    return photos


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255.0 ** 2 / mse) if mse > 0 else float("inf")


def check(export, run, map_path, names):
    photos = read_photos(export)
    held = sorted(photos)[::8]
    splats = load_splats(run)
    wmap = load_map(map_path)
    for name in names:
        i = held.index(name)
        p = photos[name]
        ours = render(splats, p["c2w"], p["K"], p["W"], p["H"], wmap)
        theirs = cv2.imread(os.path.join(run, "renders", f"val_step29999_{i:04d}.png"))[:, p["W"]:, ::-1]
        print(f"{os.path.basename(run)} {name}: our render vs the trainer's: PSNR {psnr(ours, theirs):.2f} dB")


def filter_run(run, map_path, out, mode, args):
    ck = torch.load(os.path.join(run, "ckpts", "ckpt_29999_rank0.pt"), map_location="cpu", weights_only=False)
    sp = ck["splats"]
    s, R, t = load_map(map_path)
    n = sp["means"].shape[0]
    if mode == "lidar":
        from scipy.spatial import cKDTree
        start, limit = args[0], float(args[1])
        raw = np.fromfile(start, np.uint8)
        m = int(raw[8:12].view(np.int32)[0])
        pts = raw[12:12 + 12 * m].view(np.float32).reshape(m, 3).astype(np.float64)
        world = ((sp["means"].double().numpy() - t) @ R) / s          # R^T (x - t) / s, row vectors
        d, _ = cKDTree(pts).query(world, distance_upper_bound=limit, workers=8)
        keep = d <= limit
        print(f"{os.path.basename(run)}: {n} Gaussians; nearest start point (metres): "
              f"median {np.median(np.minimum(d, 99)):.3f}; farther than {limit} m: {int((~keep).sum())} "
              f"({100 * (~keep).mean():.1f}%), kept {int(keep.sum())}")
    else:
        limit = float(args[0])
        sigma = torch.exp(sp["scales"]).double().numpy().max(1) / s   # largest sigma, metres
        keep = sigma <= limit
        print(f"{os.path.basename(run)}: {n} Gaussians; largest sigma (metres): median {np.median(sigma):.3f}, "
              f"max {sigma.max():.1f}; over {limit} m: {int((~keep).sum())} ({100 * (~keep).mean():.1f}%), "
              f"kept {int(keep.sum())}")
        for k in (2, 3):
            print(f"   (if the axis meant {k} sigma: over {limit} m would be {int((k * sigma > limit).sum())})")
    keep_t = torch.from_numpy(keep)
    out_ck = {key: val for key, val in ck.items() if key != "splats"}
    out_ck["splats"] = {key: val[keep_t] for key, val in sp.items()}
    os.makedirs(os.path.join(out, "ckpts"), exist_ok=True)
    torch.save(out_ck, os.path.join(out, "ckpts", "ckpt_29999_rank0.pt"))
    print(f"   saved {out}/ckpts/ckpt_29999_rank0.pt")


def evaluate(export, run, map_path):
    photos = read_photos(export)
    held = sorted(photos)[::8]
    splats = load_splats(run)
    wmap = load_map(map_path)
    values = []
    for name in held:
        p = photos[name]
        ours = render(splats, p["c2w"], p["K"], p["W"], p["H"], wmap)
        gt = cv2.imread(os.path.join(export, "images", name + ".png"))[:, :, ::-1]
        values.append(psnr(ours, gt))
    out = dict(psnr=float(np.mean(values)), num_GS=int(splats["means"].shape[0]), photos=len(held))
    os.makedirs(os.path.join(run, "stats"), exist_ok=True)
    json.dump(out, open(os.path.join(run, "stats", "pointwalk_eval.json"), "w"))
    print(f"{os.path.basename(run)}: our PSNR on {len(held)} held-out photos {out['psnr']:.3f} ({out['num_GS']} GS)")


TRAINING_PHOTO = "frame0150_camera1"   # index 750 in name order: 750 % 8 = 6, a training photo


def look(eye, forward_flat, down_deg):
    """camera -> world in our frame (x right, y down, z forward; up is -y), heading forward_flat, pitched down."""
    f = forward_flat / np.linalg.norm(forward_flat)
    a = np.radians(down_deg)
    z = np.cos(a) * f + np.sin(a) * np.array([0.0, 1.0, 0.0])
    x = np.cross(np.array([0.0, 1.0, 0.0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, z, eye
    return c2w


def viewpoints(export, start_points):
    photos = read_photos(export)
    assert TRAINING_PHOTO not in sorted(photos)[::8], "the training viewpoint must not be a held-out photo"
    raw = np.fromfile(start_points, np.uint8)
    n = int(raw[8:12].view(np.int32)[0])
    pts = raw[12:12 + 12 * n].view(np.float32).reshape(n, 3).astype(np.float64)
    front = [photos[k] for k in sorted(photos) if k.endswith("camera1")]
    pos = np.array([p["c2w"][:3, 3] for p in front])
    middle = pos.mean(0)
    heading = np.array([p["c2w"][:3, 2] for p in front]).mean(0)
    heading[1] = 0
    near = (np.hypot(pts[:, 0] - middle[0], pts[:, 2] - middle[2]) < 3.0) & (pts[:, 1] > middle[1] + 1.0)
    road_y = float(np.median(pts[near, 1]))
    W, H = 1280, 720
    K = np.array([[640.0, 0, 640], [0, 640.0, 360], [0, 0, 1]])   # 90 degrees across
    eye5 = np.array([middle[0], road_y - 5.0, middle[2]])
    eye30 = np.array([middle[0], road_y - 30.0, middle[2]])
    tp = photos[TRAINING_PHOTO]
    return road_y, [
        ("training camera " + TRAINING_PHOTO, tp["c2w"], tp["K"], tp["W"], tp["H"]),
        ("5 m above the road, 30 deg down", look(eye5, heading, 30), K, W, H),
        ("30 m above the scene, 60 deg down", look(eye30, heading, 60), K, W, H),
    ]


def label(img, text, h=34):
    bar = np.zeros((h, img.shape[1], 3), np.uint8)
    cv2.putText(bar, text, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate([bar, img], 0)


def views(export, start_points, out, runs):
    road_y, vps = viewpoints(export, start_points)
    tiles_dir = out[:-len(".png")] + "_tiles"
    os.makedirs(tiles_dir, exist_ok=True)
    TW = 640
    def fit(img):
        return cv2.resize(img, (TW, int(img.shape[0] * TW / img.shape[1])), interpolation=cv2.INTER_AREA)
    columns = []
    photo = cv2.imread(os.path.join(export, "images", TRAINING_PHOTO + ".png"))
    col = [label(fit(photo), "the photo (training)")]
    for name, _, _, W, H in vps[1:]:
        col.append(label(np.zeros((int(H * TW / W), TW, 3), np.uint8), "(no photo)"))
    columns.append(col)
    for spec in runs:
        lab, run, map_path = spec.split("=")
        ours_path = os.path.join(run, "stats", "pointwalk_eval.json")
        if os.path.exists(ours_path):
            st = json.load(open(ours_path))
            head = f"{lab}: PSNR {st['psnr']:.2f} (our eval)  {st['num_GS']} GS"
        else:
            st = json.load(open(os.path.join(run, "stats", "val_step29999.json")))
            head = f"{lab}: PSNR {st['psnr']:.2f}  SSIM {st['ssim']:.3f}  LPIPS {st['lpips']:.3f}  ({st['num_GS']} GS)"
        splats = load_splats(run)
        wmap = load_map(map_path)
        col = []
        for k, (name, c2w, K, W, H) in enumerate(vps):
            img = render(splats, c2w, K, W, H, wmap)[:, :, ::-1]
            cv2.imwrite(os.path.join(tiles_dir, f"{lab}_view{k + 1}.png"), img)
            col.append(label(fit(img), head if k == 0 else f"{lab}: {name}"))
        columns.append(col)
        del splats
        torch.cuda.empty_cache()
    rows = [np.concatenate([c[r] for c in columns], 1) for r in range(len(vps))]
    titles = [label(np.zeros((0, rows[0].shape[1], 3), np.uint8), f"view {k + 1}: {vps[k][0]}") for k in range(len(vps))]
    sheet = np.concatenate([np.concatenate([t, r], 0) for t, r in zip(titles, rows)], 0)
    cv2.imwrite(out, sheet)
    print(f"road at y = {road_y:.2f} m (our world, y down); saved {out} ({sheet.shape[1]} x {sheet.shape[0]}) and {tiles_dir}/")


if __name__ == "__main__":
    if len(sys.argv) >= 6 and sys.argv[1] == "filter":
        filter_run(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6:])
    elif len(sys.argv) == 5 and sys.argv[1] == "evaluate":
        evaluate(sys.argv[2], sys.argv[3], sys.argv[4])
    elif len(sys.argv) >= 6 and sys.argv[1] == "views":
        views(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
    elif len(sys.argv) >= 5 and sys.argv[1] == "check":
        check(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:] or ["frame0000_camera1"])
    else:
        raise SystemExit(__doc__)
