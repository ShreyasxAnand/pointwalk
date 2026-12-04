# gsplat experiment (step 11, frozen)

Gaussian splatting from the static coloured Waymo cloud, with gsplat 1.5.3 as
a black box. Frozen by the user on 2026-11-29: results poor, check not passed.
Moved out of `production/` on 2026-12-04. Almost all of this folder was
written by Claude; the user wrote no kernel or trainer for it.

Production never uses anything here. This folder uses production: its C++
includes production's headers (`-I<repo>/production`) and builds with
`production/nvcc.sh`.

## Files

| File | What |
| --- | --- |
| `run_export.py` | The step 11 commands that were in `production/run.py`: `--merge` (cloud + seen file), `--export`, `--pixel-check F --distort` |
| `merge_drive_seen.cu` | Copy of `production/merge_drive.cu` (2026-12-04) plus `--seen`, `--frames`, `--seen-cameras`. Without them it writes the same cloud, byte for byte |
| `check_camera_pixels_distort.cu` | Copy of `production/check_camera_pixels.cu` (2026-12-04) plus `--distort` |
| `export_cameras.cu` | Each photo's camera → world pose and lens, moving-object outlines, sample pixels |
| `lens.h` | `LensDistortion`, `distortPixel`, `waymoLensDistortion`, `loadWaymoLensDistortions` (were in production's geometry.h and adapters) |
| `seenfile.h` | The seen file (1 byte per dot), frame per dot, cameras per dot |
| `thin_points.py` | Start points: one dot per cell, unseen dots dropped; per-photo lists (`tracks.npz`) |
| `export_colmap.py` | Trainer input: undistorted photos, masks, COLMAP `sparse/0`, depth lists, `--holdout` |
| `check_export.py` | Export check: trainer's COLMAP reader vs our pixels, limit 0.5 px |
| `render_views.py`, `eval_holdout.py`, `sheet_and_flythrough.py` | Render checkpoints, held-out scores, sheets and fly-through |
| `score_segments.py` | Ranks Waymo segments from small tables (used to pick the second segment) |
| `tests/test_thin_points.py`, `tests/test_tracks.py` | Python tests (`test_tracks.py` needs `~/venvs/gsplat312` for OpenCV) |

## Run

```sh
source ~/venvs/pointwalk/bin/activate
python experiments/gsplat/run_export.py <segment> --merge --depth-files
python experiments/gsplat/run_export.py <segment> --export --cell 0.05 --depth --holdout 89-108
# then the trainer: see the top of run_export.py
```

Output: `~/data/pointwalk_out/experiments/gsplat/<segment>/` (all step 11
exports, runs, reports, `logs/`, `segment_choice/`). The
`*_world_static_color.bin` there is a hard link to production's file of the
same name. Paths written inside old runs (e.g. a run's `cfg.yml`) still name
the places they had before the move.

Outside the repo: `~/venvs/gsplat312` (Python 3.12, numpy < 2, pycolmap),
`~/venvs/gsplat`, `~/tools/gsplat/` (1.5.3 checkout, `simple_trainer.py`,
`simple_viewer.py`).
