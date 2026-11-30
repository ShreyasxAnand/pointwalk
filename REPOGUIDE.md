# Repo guide

Every file in the repo: what it is and what it connects to.
Written 2026-11-30, at commit b814261 plus the step 11 files still uncommitted.

## The big picture

The repo has two halves and two leftovers.

| Part | Folders | What it is | Status |
| --- | --- | --- | --- |
| **production** | `production/` | The real pipeline: Waymo data → point cloud → checks → gsplat export | the code we work on |
| **dev** | `src/`, `io/`, `waymo/`, `viewer/`, `tests/`, `tools/` | Steps 0–7 as first written: synthetic scene, renderer, viewer, first Waymo reader, all the tests | still used: viewer, tests, build script |
| retired | `notebooks/` | Colab notebooks | not used since the move to AWS |
| parked | `experiments/realplace/` | USGS aerial lidar side experiment | nothing depends on it |

Rules that hold the halves apart:
- production never includes anything from dev.
- dev does include some files from production, and that is how the duplicates are kept in sync: `Point`, `Color`, the pano math and `panoDepthKernel`.
- Everything is compiled by `tools/nvcc.sh` (GPU) or by g++ with `-ffp-contract=off` (CPU tests).

## How data flows (production)

```
Waymo Parquet (Google Cloud, or ~/data/waymo/raw)
   │  production/waymo/convert.py
   ▼
production/data/<segment>/            (link → ~/data/waymo/<segment>)
   range/frameFFFF_laserL.bin, range/frameFFFF_laser1_pose.bin, calibration.bin,
   poses.bin, boxes.bin, camera_calibration.bin, photos, lidar_camera_projection
   │  read by waymo/waymofile.h → adapters/waymo_frame.h + adapters/waymo_adapter.h
   │  math in generic/geometry.h, kernels in generic/kernels.cuh, launched by generic/launch.cuh
   ▼
programs (production/*.cu, compiled and started by production/run.py into production/build/)
   waymo_to_points ─► output/<segment>/frameFFFF_laserL_vehicle.bin    one frame
   merge_drive     ─► output/<segment>/<segment>_world[_static].bin   whole drive
                      (+ _seen.bin, _frames.bin, _seen_cameras.bin for step 11)
   check_held_out, check_points_in_boxes, check_camera_pixels ─► printed check results
   export_cameras  ─► cameras_export.txt (photo poses, masks outlines, sample pixels)
   │
   ▼  production/gsplat/*.py (run in ~/venvs/gsplat312)
output/<segment>/gsplat*/             COLMAP folder for the trainer
   │  gsplat simple_trainer.py (outside the repo: ~/tools/gsplat/examples)
   ▼
output/<segment>/run_*/ckpts/*.pt  ─► eval_holdout.py, render_views.py, sheet_and_flythrough.py
```

A point-cloud file (`PWSCENE1` header, `production/generic/pointcloud.h`) can be opened in the dev viewer: `viewer/server.py` + `src/viewer.cu`.

## Top level

| File | What | Connects to |
| --- | --- | --- |
| `README.md` | Old project readme (title "scene-viz"); describes the Colab flow | out of date: Colab is retired |
| `REPOGUIDE.md` | This file | — |
| `requirements.txt` | The one Python env, `~/venvs/pointwalk` (Python 3.13) | everything Python except `experiments/realplace/` and `production/gsplat/` |
| `.gitignore` | Ignores build output, images, `*.bin`, `*.mp4`, CLAUDE.md, PROGRESS*.md, `production/data`, `production/output` | — |
| `.gitattributes` | Marks `*.ipynb` as vendored, so GitHub's language stats skip them | — |
| `CLAUDE.md` (ignored) | Instructions for Claude: how we work, machine, commands, architecture | local only, never committed |
| `PROGRESS.md` (ignored) | The full record: Status table, Machine, Numbers, session log | local only |
| `PROGRESS_CHARTS.md` (ignored) | Every chart you sent and how it was measured | local only |

## production/ (the pipeline)

### Programs and driver

| File | What | Connects to |
| --- | --- | --- |
| `run.py` | The one entry point. Lists segments, compiles any program whose sources are newer (via `tools/nvcc.sh`, into `production/build/`), runs it, and for `--export` runs the gsplat scripts | starts every `.cu` below and `gsplat/thin_points.py`, `export_colmap.py`, `check_export.py` |
| `README.md` | Pipeline stages and run commands | — |
| `waymo_to_points.cu` | Step 7: one range image → one frame's dots in the vehicle frame (motion compensated unless `--no-compensation`) | `adapters/waymo_frame.h`, `generic/launch.cuh`, `generic/pointcloud.h`; `run.py <segment> --frame F` |
| `merge_drive.cu` | Steps 8–11: every frame → one world-frame cloud. `--static` drops moving objects, `--color` colours from photos, `--seen`/`--frames`/`--seen-cameras` write step 11 side files | `adapters/*`, `generic/launch.cuh`, `moving_objects.h`, `photo.h`, `pointcloud.h`, `seenfile.h`; `run.py --merge` |
| `check_held_out.cu` | Step 8 check: frame K's dots as a 360 depth picture from frame F's sensor vs F's ranges | `generic/launch.cuh` (`panoDepthGPU`), `moving_objects.h`, `adapters/*`; `run.py --check F --against K` |
| `check_points_in_boxes.cu` | Step 9 check: our dots per Waymo box vs Waymo's own count, with a mirrored-box control | `geometry.h` (`insideObjectBox`), `adapters/waymo_frame.h`; `run.py --count-check` |
| `check_camera_pixels.cu` | Step 10 check: our pixel per dot vs Waymo's `lidar_camera_projection`; `--distort` adds lens distortion | `geometry.h` (`cameraToPixel`, `distortPixel`), `photo.h`, `adapters/waymo_frame.h`; `run.py --pixel-check F` |
| `export_cameras.cu` | Step 11, host only: each photo's camera → world pose and lens, moving-object outlines, sample pixels | `pointcloud.h`, `moving_objects.h`, `adapters/*`; output read by `gsplat/export_colmap.py` |

### production/generic/ (no Waymo knowledge)

| File | What | Included by |
| --- | --- | --- |
| `cpu_and_gpu.h` | The `HD` macro (`__host__ __device__` under nvcc, nothing under g++) | `geometry.h` |
| `point.h` | `Point` (x, y, z). Written straight to disk | almost everything; also `src/point.h` |
| `color.h` | `Color` (r, g, b). Written straight to disk | almost everything; also `src/image.h` |
| `geometry.h` | All CPU+GPU math, by step: pano (4), unprojection (7), `Transform` (8), boxes (9), camera pixel (10), lens distortion (11) | kernels, launch, adapters, every check program, many tests, `src/pano.h`, `src/rangepoints.h` |
| `kernels.cuh` | Every `__global__` kernel: `panoDepthKernel`, `rangeToVehicleKernel`, `vehicleToWorldKernel`, `dropInObjectBoxesKernel`, `colorFromPhotoKernel` | `launch.cuh`, GPU tests, `src/pano.cu` |
| `launch.cuh` | Host functions that copy to the GPU, launch a kernel and copy back (`rangeToVehicleGPU`, `vehicleToWorldGPU`, ...), and `CHECK` | every production `.cu` program, GPU tests |
| `range_image.h` | `SensorModel` (fixed for a drive) and `RangeFrame` (one per frame) | `launch.cuh`, `adapters/waymo_frame.h` |
| `moving_objects.h` | Step 9, host only: `findMovingObjects`, `keepMovingBoxes`, `movingObjectMinTravel` | `adapters/waymo_frame.h`, `merge_drive.cu`, `check_held_out.cu`, `export_cameras.cu`, `tests/test_moving_objects.cpp` |
| `photo.h` | Step 10: `Photo` (a decoded image), `ReferencePixel` | `launch.cuh`, `adapters/waymo_frame.h`, `merge_drive.cu`, `check_camera_pixels.cu` |
| `pointcloud.h` | Read and write the `PWSCENE1` point-cloud file | `waymo_to_points.cu`, `merge_drive.cu`, `export_cameras.cu`; same layout as `src/scenefile.h` and `gsplat/thin_points.py` |
| `seenfile.h` | Step 11: the seen file (1 byte per dot), the frame per dot, the cameras per dot | `merge_drive.cu`; read by `gsplat/thin_points.py` |

### production/adapters/ (the only code that knows Waymo)

| File | What | Included by |
| --- | --- | --- |
| `waymo_adapter.h` | Waymo numbers → ours: tilt per row, turn per column, mount, vehicle → world pose, boxes, camera model, lens, motion compensation (`waymoCaptureToFrameVehicle`) | `waymo_frame.h`, `merge_drive.cu`, `check_held_out.cu`, `export_cameras.cu`, the `tests/test_waymo_*.cpp` and `test_motion_compensation.cpp` |
| `waymo_frame.h` | Loaders, the only way into Waymo data: `loadWaymoSensor`, `loadWaymoFrame`, `loadWaymoPoses`, cameras, photos, boxes, compensation | every production `.cu` program, GPU tests |

### production/waymo/ (step 1: Parquet → .bin)

| File | What | Connects to |
| --- | --- | --- |
| `convert.py` | Converts one segment: range images, per-box poses, calibration, poses, boxes, cameras, photos, Waymo's pixel projections | uses `wod_tables.py`; writes `production/data/<segment>/` |
| `wod_tables.py` | Names and paths of the Waymo v2 tables | `convert.py`, `inspect_segment.py` |
| `inspect_segment.py` | Prints what is really in a segment, to check `DATA_FORMAT.md` against | `wod_tables.py` |
| `score_segments.py` | Scores segments from small tables (weather, speed, turn, moving objects) to pick one | reads Google Cloud directly; needs your gcloud login |
| `waymofile.h` | C++ readers for every file `convert.py` writes | `adapters/*` |
| `DATA_FORMAT.md` | What Waymo stores, and the byte layout `convert.py` writes | documents `convert.py` ↔ `waymofile.h` |
| `requirements.txt` | Packages for the converter | covered by the top-level `requirements.txt` |

### production/gsplat/ (step 11, frozen; Python, run in `~/venvs/gsplat312`)

| File | What | Connects to |
| --- | --- | --- |
| `thin_points.py` | Start points: one dot per cell (0.15 or 0.05 m), mean position and colour, unseen dots dropped; per-photo point lists (`tracks.npz`) | reads `merge_drive` output + seen files; `run.py --export`; tests `test_thin_points.py`, `test_tracks.py` |
| `export_colmap.py` | Writes the trainer's input: undistorted photos, masks, COLMAP `sparse/0`, depth observations, `--holdout` block | reads `export_cameras` output and `thin_points` output |
| `check_export.py` | Export check: trainer's own COLMAP reader vs our `cameraToPixel` samples, limit 0.5 px | reads `export_colmap` output |
| `render_views.py` | Renders checkpoints from our cameras; modes `check`, `views`, `filter`, `evaluate` | gsplat's public `rasterization`; used by `sheet_and_flythrough.py` |
| `eval_holdout.py` | PSNR, SSIM, LPIPS and depth error on the held-out photos | export folder, `tracks.npz`, a checkpoint |
| `sheet_and_flythrough.py` | Three-view sheet and fly-through mp4 | imports `render_views.py` |

### production/ links and build output (ignored)

| Path | What |
| --- | --- |
| `data` | link → `~/data/waymo` (converted segments) |
| `output` | link → `~/data/pointwalk_out` (clouds, exports, runs, reports) |
| `build/` | compiled production programs, made by `run.py` |

## dev: src/ (steps 0–7, renderer, viewer program)

Programs (each `.cu` with a `main`, built with `tools/nvcc.sh src/X.cu -o build/X`, run inside `build/`):

| File | What | Connects to |
| --- | --- | --- |
| `step0.cu` | Step 0: the two `atomicMinFloat` versions. No `main`, included by nothing | copied by hand into `project.cu` and `bench.cu` |
| `project.cu` | Steps 1–2: synthetic floor + ball, depth and colour render, GPU vs CPU. Writes `scene.bin`, `color.ppm`, `depth.pgm`, `points.txt`, `pixels.txt` | `camera.h`, `image.h`, `pack.h`, `point.h`, `kernels.h`, `scenefile.h` |
| `bench.cu` | Timing of the depth kernel, both atomicMin versions, at 100K / 1M / 10M dots | standalone |
| `pano.cu` | Step 4: 360 depth picture of `scene.bin`, GPU vs CPU; writes `pano_cpu.pgm`, `pano_gpu.pgm` | `pano.h`, `scenefile.h`, `production/generic/kernels.cuh` |
| `range_to_points.cu` | Step 7, first version: converted Waymo range image → dots, GPU vs CPU; writes `frameFFFF_laserL_points.bin` | `rangepoints.h`, `scenefile.h`, `io/waymo/*` |
| `viewer.cu` | Step 3: the viewer's drawing program, a line protocol on stdin/stdout | `kernels.h`, `move.h`, `scenefile.h`; started by `viewer/server.py` and `viewer/replay.py` |

Headers:

| File | What | Included by |
| --- | --- | --- |
| `point.h` | Forwards to `production/generic/point.h` | all of `src/` |
| `image.h` | `writePPM`/`writePGM`; takes `Color` from production | `project.cu`, `pano.cu`, `viewer.cu`, `scenefile.h`, realplace |
| `camera.h` | `Camera` and `setPose` (step 1) | `project.cu`, `viewer.cu`, `pano.h`, tests |
| `pack.h` | Step 2: glue depth + dot index into 64 bits | `kernels.h`, `project.cu`, `test_pack.cpp` |
| `kernels.h` | Step 2 kernels `colorKernel`, `resolveKernel` | `project.cu`, `viewer.cu` |
| `move.h` | Step 3: `Pose`, `applyMove` (one key press) | `viewer.cu` |
| `pano.h` | Step 4 CPU reference (math from production `geometry.h`) | `pano.cu`, `test_pano.cpp`, `test_rangepoints.cpp` |
| `rangepoints.h` | Step 7 CPU reference and `SensorToScene` | `range_to_points.cu`, `io/waymo/waymo_adapter.h`, `test_rangepoints.cpp` |
| `scenefile.h` | Read and write `PWSCENE1` (same layout as production's `pointcloud.h`) | `project.cu`, `pano.cu`, `viewer.cu`, `range_to_points.cu` |

## dev: io/waymo/ and waymo/ (older copies of the Waymo reader)

These are the step 6–7 versions. production has newer, larger copies of every one of them.

| File | Newer copy | What |
| --- | --- | --- |
| `io/waymo/waymofile.h` | `production/waymo/waymofile.h` | Readers for range, calibration, poses only |
| `io/waymo/waymo_adapter.h` | `production/adapters/waymo_adapter.h` | Tilt, turn and mount only, into `src/rangepoints.h`'s `SensorToScene` |
| `io/waymo/read_frame.cpp` | — | Tiny g++ check: print one range image's size and first ranges |
| `waymo/convert.py` | `production/waymo/convert.py` | Writes range, calibration, poses only |
| `waymo/wod_tables.py` | `production/waymo/wod_tables.py` | Table names |
| `waymo/inspect_segment.py` | `production/waymo/inspect_segment.py` | Same apart from one list of tables |
| `waymo/DATA_FORMAT.md` | `production/waymo/DATA_FORMAT.md` | Format for the three file kinds |
| `waymo/requirements.txt` | `production/waymo/requirements.txt` | — |

`src/range_to_points.cu` is the only program still using `io/waymo/`.

## dev: viewer/

| File | What | Connects to |
| --- | --- | --- |
| `server.py` | Web server: page keys in, JPEG out; drives `build/viewer` | starts `src/viewer.cu`'s program; serves `index.html` |
| `index.html` | The page you open at `http://localhost:<port>` | talks to `server.py` |
| `replay.py` | Scripted 10 s walk, writes `walk.mp4`, `walk_timing.csv`, `walk_timing.png` | starts `build/viewer` |

The gsplat checkpoints have their own viewer, outside the repo (`~/tools/gsplat/examples/simple_viewer.py`).

## dev: tests/

CPU tests, all run by `./tests/run.sh` (g++, `-Isrc`):

| File | Tests |
| --- | --- |
| `test_camera.cpp` | `src/camera.h` (step 1) |
| `test_pack.cpp` | `src/pack.h` (step 2) |
| `test_pano.cpp` | `src/pano.h` (step 4) |
| `test_rangepoints.cpp` | `src/rangepoints.h` (step 7), round trips with `camera.h`, `pano.h` |
| `test_transforms.cpp` | `Transform` in production `geometry.h` (step 8) |
| `test_waymo_pose_per_box.cpp` | `waymoVehicleToWorldPerBox` (step 8) |
| `test_inside_object_box.cpp` | `insideObjectBox` (step 9) |
| `test_waymo_box.cpp` | `waymoBoxToObjectBox` (step 9) |
| `test_moving_objects.cpp` | `production/generic/moving_objects.h` (step 9) |
| `test_camera_pixel.cpp` | `cameraToPixel` (step 10) |
| `test_waymo_camera.cpp` | `waymoCameraModel` (step 10) |
| `test_motion_compensation.cpp` | `waymoCaptureToFrameVehicle` and friends |

GPU tests, all run by `./tests/run_gpu.sh` (`tools/nvcc.sh`); they test production kernels:

| File | Tests |
| --- | --- |
| `test_range_to_vehicle_kernel.cu` | `rangeToVehicleKernel` |
| `test_range_to_vehicle_gpu.cu` | `rangeToVehicleGPU` |
| `test_vehicle_to_world_kernel.cu` | `vehicleToWorldKernel` |
| `test_drop_in_object_boxes_kernel.cu` | `dropInObjectBoxesKernel` (needs converted data) |
| `test_color_from_photo_kernel.cu` | `colorFromPhotoKernel` (needs converted data) |

Python tests, **not** run by either script (run each with `~/venvs/pointwalk/bin/python tests/<file>`):

| File | Tests |
| --- | --- |
| `test_thin_points.py` | `production/gsplat/thin_points.py` on a hand-made cloud |
| `test_tracks.py` | per-photo point lists in `thin_points.py` |

`.gitkeep` is left over from when the folder was empty.

## tools/

| File | What |
| --- | --- |
| `nvcc.sh` | The one place for nvcc flags: sm_75 + sm_89, `-fmad=false`, `-ffp-contract=off`, `-L/opt/pytorch/cuda/lib`. Used by `run.py`, `tests/run_gpu.sh` and by hand |

## notebooks/ (retired: Colab)

| File | What it did |
| --- | --- |
| `launcher.ipynb` | Clone, compile, run, show a picture |
| `viewer.ipynb` | Start the viewer on Colab |
| `replay.ipynb` | Scripted walk and timings |
| `compare.ipynb` | Old vs new viewer, same session |
| `3d.ipynb` | Early Colab scratch (first cell is `!nvidia-smi`) |

## experiments/realplace/ (parked)

USGS aerial lidar in the viewer, plus a pipeline that adds walls and paints them. Its own `README.md` explains it. It uses `src/` headers (`camera.h`, `image.h`, `pack.h`, `point.h`, `scenefile.h`, `move.h`); nothing uses it.

| File | What |
| --- | --- |
| `fetch_place.py` | Download aerial lidar, write a scene file |
| `make_walls.py`, `make_route.py`, `paint_route.py` | Stages 2–4: walls, camera stops, painting |
| `kernels_real.h`, `viewer_real.cu` | Viewer variant with sky and dot size |
| `pipeline.ipynb`, `stanford.ipynb` | Colab notebooks for it |

## Outside the repo

| Path | What |
| --- | --- |
| `~/venvs/pointwalk` | Main Python env; its activate script puts nvcc on PATH |
| `~/venvs/gsplat312` | Python 3.12 env for gsplat and pycolmap (needs numpy < 2) |
| `~/tools/gsplat/` | gsplat 1.5.3 checkout; `examples/simple_trainer.py` and `simple_viewer.py` |
| `~/data/waymo/` | Converted segments (`production/data` points here) |
| `~/data/pointwalk_out/` | All production output; per segment: clouds, `gsplat*` exports, `run_*` checkpoints, `REPORT.md`; also `segment_choice/`, `logs/` |
| `build/` (in repo, ignored) | Dev programs, test binaries, and the dev programs' output files |

## Out of date or confusing

- `README.md` (top level) still describes Colab and the old name "scene-viz".
- `SCAFFOLD` comments in `src/rangepoints.h`, `src/range_to_points.cu` and `io/waymo/waymo_adapter.h` say the bodies are empty. They were filled in at step 7.
- `src/viewer.cu`'s top comment says it runs on Colab.
- `io/waymo/` and `waymo/` are older copies of the production files above.
- `tests/test_*.py` are not in either run script.
