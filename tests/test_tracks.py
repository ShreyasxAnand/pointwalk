"""Test of the step 11 per-photo point lists (depth loss), CPU, no data.

    ~/venvs/pointwalk/bin/python tests/test_tracks.py

thin_points.photo_tracks: for each (frame, camera) photo, the sorted cells
that hold a seen dot of that frame which that camera sees (bit camera - 1).
export_colmap.sample_evenly: at most `cap` items, evenly spaced, in order.
Written before the code (step 11, run 1c).
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "production", "gsplat"))
import thin_points  # noqa: E402

failed = 0


def check(ok, what):
    global failed
    print(("PASS  " if ok else "FAIL  ") + what)
    failed += not ok


# Six seen dots: cell, frame, camera bits (bit 0 = camera 1 ... bit 4 = camera 5).
cell = np.array([3, 3, 7, 1, 7, 2])
frame = np.array([0, 0, 0, 1, 1, 1])
bits = np.array([0b00001, 0b00011, 0b10000, 0b00001, 0b00001, 0b00000])
# frame 0: camera 1 sees cells 3 (twice); camera 2 sees 3; camera 5 sees 7.
# frame 1: camera 1 sees 1 and 7; dot 5 has no camera bit (seen by none): ignored.
tracks = thin_points.photo_tracks(cell, frame, bits)
check(sorted(tracks) == [(0, 1), (0, 2), (0, 5), (1, 1)], f"photos with points {sorted(tracks)}")
check(list(tracks.get((0, 1), [])) == [3], f"frame 0 camera 1: cell 3 once {list(tracks.get((0, 1), []))}")
check(list(tracks.get((0, 2), [])) == [3], "frame 0 camera 2: cell 3")
check(list(tracks.get((0, 5), [])) == [7], "frame 0 camera 5: cell 7")
check(list(tracks.get((1, 1), [])) == [1, 7], f"frame 1 camera 1: cells 1, 7 sorted {list(tracks.get((1, 1), []))}")
check((1, 2) not in tracks, "no bit, no photo")

try:
    import export_colmap  # needs OpenCV: the gsplat312 environment
except ImportError:
    export_colmap = None
    print("SKIP  sample_evenly (no OpenCV here; run with ~/venvs/gsplat312/bin/python)")
if export_colmap is not None:
    s = export_colmap.sample_evenly(np.arange(10), 20)
    check(list(s) == list(range(10)), "under the cap: all kept")
    s = export_colmap.sample_evenly(np.arange(100, 200), 10)
    check(len(s) == 10 and len(set(s)) == 10, f"cap 10 of 100: 10 distinct {list(s)}")
    check(list(s) == list(range(100, 200, 10)), "evenly spaced: every 10th from the first")
    s = export_colmap.sample_evenly(np.arange(7), 3)
    check(list(s) == [0, 2, 4], f"cap 3 of 7: floor(i * 7 / 3) -> 0, 2, 4 {list(s)}")

print(f"{failed} check(s) failed")
sys.exit(1 if failed else 0)
