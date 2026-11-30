"""Score a trained run on the held-out photos (holdout.txt), gsplat's public rasterization only.

    python eval_holdout.py <export folder> <run folder> <start points.bin> [--ckpt NAME]

The run must be trained with --no-normalize-world-space, so the checkpoint is in
our world frame. For every held-out photo (full size, the exported camera):
  PSNR, SSIM (torchmetrics), LPIPS (torchmetrics, AlexNet, as the trainer's
  default lpips_net) of the render against the exported photo;
  geometry: the photo's lidar depth list (tracks.npz: the start points its own
  frame's lidar saw through this camera), each point's depth z in the camera
  frame vs the rendered expected depth (render_mode RGB+ED) at its pixel;
  |render - lidar| over all points of all held-out photos, median in cm.
Writes <run>/stats/holdout_eval.json and prints one line.
"""

import json
import os
import sys

import cv2
import numpy as np
import torch
from gsplat import rasterization
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity


def main():
    export, run, start = sys.argv[1:4]
    ckpt_name = sys.argv[5] if len(sys.argv) > 5 and sys.argv[4] == "--ckpt" else "ckpt_29999_rank0.pt"
    held = [l.strip().removesuffix(".png") for l in open(os.path.join(export, "holdout.txt")) if l.strip()]
    cams = {}
    for line in open(os.path.join(export, "cameras_export.txt")):
        if line.startswith("P"):
            v = line.split()
            cams[f"frame{int(v[2]):04d}_camera{int(v[3])}"] = dict(
                frame=int(v[2]), camera=int(v[3]), W=int(v[4]), H=int(v[5]),
                K=np.array([[float(v[6]), 0, float(v[8])], [0, float(v[7]), float(v[9])], [0, 0, 1]]),
                R=np.array(v[15:24], float).reshape(3, 3), t=np.array(v[24:27], float))
    tr = np.load(os.path.join(export, "tracks.npz"))
    frames, cameras, offset, cells = tr["frame"], tr["camera"], tr["offset"], tr["cells"]
    lists = {(int(f), int(c)): cells[offset[k]:offset[k + 1]] for k, (f, c) in enumerate(zip(frames, cameras))}
    raw = np.fromfile(start, np.uint8)
    n = int(raw[8:12].view(np.int32)[0])
    pts = raw[12:12 + 12 * n].view(np.float32).reshape(n, 3).astype(np.float64)

    sp = torch.load(os.path.join(run, "ckpts", ckpt_name), map_location="cuda", weights_only=False)["splats"]
    means, quats = sp["means"], sp["quats"]
    scales, opac = torch.exp(sp["scales"]), torch.sigmoid(sp["opacities"])
    colors = torch.cat([sp["sh0"], sp["shN"]], 1)
    psnr = PeakSignalNoiseRatio(data_range=1.0).cuda()
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).cuda()
    lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).cuda()
    ps, ss, ls, gaps = [], [], [], []
    for name in held:
        c = cams[name]
        w2c = np.eye(4)
        w2c[:3, :3] = c["R"].T
        w2c[:3, 3] = -c["R"].T @ c["t"]
        viewmat = torch.tensor(w2c, dtype=torch.float32, device="cuda")[None]
        K = torch.tensor(c["K"], dtype=torch.float32, device="cuda")[None]
        with torch.no_grad():
            out, _, _ = rasterization(means, quats, scales, opac, colors, viewmat, K, c["W"], c["H"],
                                      sh_degree=3, render_mode="RGB+ED")
        img = out[0, ..., :3].clamp(0, 1)
        depth = out[0, ..., 3].cpu().numpy()
        gt = torch.tensor(cv2.imread(os.path.join(export, "images", name + ".png"))[:, :, ::-1] / 255.0,
                          dtype=torch.float32, device="cuda")
        a, b = img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]
        ps.append(psnr(a, b).item())
        ss.append(ssim(a, b).item())
        ls.append(lpips(a, b).item())
        # lidar depth list of this photo: start points -> camera frame -> pixel
        X = (pts[lists.get((c["frame"], c["camera"]), np.zeros(0, int))] - c["t"]) @ c["R"]   # R^T (x - t)
        X = X[X[:, 2] > 0.1]
        u = c["K"][0, 0] * X[:, 0] / X[:, 2] + c["K"][0, 2]
        v = c["K"][1, 1] * X[:, 1] / X[:, 2] + c["K"][1, 2]
        ok = (u >= 0) & (u < c["W"]) & (v >= 0) & (v < c["H"])
        gaps.append(np.abs(depth[v[ok].astype(int), u[ok].astype(int)] - X[ok, 2]))
    gaps = np.concatenate(gaps)
    res = dict(photos=len(held), psnr=float(np.mean(ps)), ssim=float(np.mean(ss)), lpips=float(np.mean(ls)),
               geometry_cm=float(np.median(gaps) * 100), geometry_points=int(len(gaps)),
               geometry_p90_cm=float(np.quantile(gaps, 0.9) * 100), num_GS=int(means.shape[0]), ckpt=ckpt_name)
    os.makedirs(os.path.join(run, "stats"), exist_ok=True)
    json.dump(res, open(os.path.join(run, "stats", "holdout_eval.json"), "w"))
    print(f"{os.path.basename(run)} ({ckpt_name}): {len(held)} held-out photos: PSNR {res['psnr']:.3f}, "
          f"SSIM {res['ssim']:.4f}, LPIPS {res['lpips']:.4f}; geometry median |render - lidar| "
          f"{res['geometry_cm']:.2f} cm (90% {res['geometry_p90_cm']:.1f} cm, {len(gaps)} points); "
          f"{res['num_GS']} Gaussians")


if __name__ == "__main__":
    main()
