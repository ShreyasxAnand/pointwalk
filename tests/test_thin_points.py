"""Test of production/gsplat/thin_points.py on a hand-made cloud (CPU, no data).

    ~/venvs/pointwalk/bin/python tests/test_thin_points.py
"""

import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "production", "gsplat"))
import thin_points  # noqa: E402

failed = 0


def check(ok, what):
    global failed
    print(("PASS  " if ok else "FAIL  ") + what)
    failed += not ok


# Cell 0.15 m. Dots:
#   0, 1, 2: cell (0, 0, 0), seen -> mean (0.05, 0.06, 0.07), colour mean (20, 40, 61) -> rounds to (20, 40, 61)
#   3:       cell (0, 0, 0), NOT seen, far colour: must not move the mean
#   4:       cell (-1, 0, 6) (x = -0.01 floors to -1), seen
#   5:       cell (1, 0, 0) (x = 0.15 exactly), NOT seen: the cell must not appear
pts = np.array([[0.01, 0.02, 0.03], [0.05, 0.06, 0.07], [0.09, 0.10, 0.11],
                [0.14, 0.14, 0.14], [-0.01, 0.00, 0.90], [0.15, 0.0, 0.0]], np.float32)
colors = np.array([[10, 30, 60], [20, 40, 61], [30, 50, 62], [255, 255, 255], [7, 8, 9], [1, 1, 1]], np.uint8)
seen = np.array([1, 1, 1, 0, 1, 0], np.uint8)

with tempfile.TemporaryDirectory() as d:
    cloud, seenfile, out = (os.path.join(d, n) for n in ("c.bin", "c_seen.bin", "out.bin"))
    thin_points.write_cloud(cloud, pts, colors)
    with open(seenfile, "wb") as f:
        f.write(b"PWSEEN01" + np.int32(len(seen)).tobytes() + seen.tobytes())
    r = subprocess.run([sys.executable, os.path.join(HERE, "..", "production", "gsplat", "thin_points.py"),
                        cloud, seenfile, out], capture_output=True, text=True)
    check(r.returncode == 0, f"runs (exit {r.returncode}) {r.stderr.strip()}")
    p, c = thin_points.read_cloud(out)
    check(len(p) == 2, f"2 cells out (got {len(p)}): the unseen-only cell is gone")
    order = np.argsort(p[:, 2])                       # cell (0,0,0) first, z ~ 0.07; then z = 0.9
    p, c = p[order], c[order]
    check(np.allclose(p[0], [0.05, 0.06, 0.07], atol=1e-6), f"mean position of the 3 seen dots {p[0]}")
    check(list(c[0]) == [20, 40, 61], f"mean colour, unseen dot left out {list(c[0])}")
    check(np.allclose(p[1], [-0.01, 0.0, 0.9], atol=1e-6) and list(c[1]) == [7, 8, 9],
          f"single dot cell kept as is {p[1]} {list(c[1])}")

print(f"{failed} check(s) failed")
sys.exit(1 if failed else 0)
