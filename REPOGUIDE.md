# Repo guide

Every file in the repo: what it is and what it connects to.
Rewritten 2026-12-04 after the reorganization (production stands alone,
splatting moved to an experiment, the old dev half archived in history/).

## The big picture

| Part | Folder | What it is | Status |
| --- | --- | --- | --- |
| **production** | `production/` | The user's work: lidar + camera → 3D point cloud, and 3D → 2D viewer | the code we work on |
| gsplat experiment | `experiments/gsplat/` | Gaussian splatting with gsplat as a black box (step 11), almost all Claude's | frozen 2026-11-29 |
| realplace experiment | `experiments/realplace/` | USGS aerial lidar side experiment | parked 2026-11-22 |
| history | `history/` | Steps 0–7 as first written, the old Waymo reader, Colab notebooks | archive |

Rules that hold the parts apart:
- production includes nothing from outside `production/`, and never mentions the experiments or history.
- The experiments may use production (`-I<repo>/production`, `production/nvcc.sh`).
- history uses nothing outside itself: the production headers it needed are frozen copies in `history/production_1eb4124/`.
- Every nvcc build goes through `production/nvcc.sh`; CPU tests use g++ with `-ffp-contract=off`.

## How data flows

```
Waymo Parquet (Google Cloud, or ~/data/waymo/raw)
   │  production/waymo/convert.py
   ▼
production/data/<segment>/            (link → ~/data/waymo/<segment>)
   range/, calibration.bin, poses.bin, boxes.bin, camera_calibration.bin, camera/ photos, Waymo pixels
   │  waymo/waymofile.h → adapters/waymo_frame.h + adapters/waymo_adapter.h
   │  math: generic/geometry.h   kernels: generic/kernels.cuh   launchers: generic/launch.cuh
   ▼
production programs (compiled and started by production/run.py into production/build/)
   waymo_to_points ─► output/<segment>/frameFFFF_laserL_vehicle.bin    one frame
   merge_drive     ─► output/<segment>/<segment>_world[_static][_color][_holdFFFF].bin
   check_held_out, check_points_in_boxes, check_camera_pixels ─► printed check results
   ▼
production/viewer.cu ◄── production/viewer/server.py ◄── browser (http://localhost:<port>)
```

`production/output` links to `~/data/pointwalk_out`. The experiment's output
is `~/data/pointwalk_out/experiments/gsplat/<segment>/`.

## Top level

| File | What |
| --- | --- |
| `README.md` | What the project is, the layout, a quick start |
| `REPOGUIDE.md` | This file |
| `requirements.txt` | The one Python env, `~/venvs/pointwalk` (Python 3.13); everything except the gsplat trainer and realplace |
| `.gitignore` | Build output, images, `*.bin`, `*.mp4`, CLAUDE.md, PROGRESS*.md, `production/data`, `production/output` |
| `.gitattributes` | Marks `*.ipynb` as vendored for GitHub's language stats |
| `CLAUDE.md`, `PROGRESS.md`, `PROGRESS_CHARTS.md` (ignored) | Instructions for Claude; the full record; charts. Local only |

## production/

### Programs, driver, build

| File | What | Connects to |
| --- | --- | --- |
| `run.py` | Pipeline 1's driver: lists segments, compiles a program when a source is newer (`nvcc.sh`, into `build/`), runs it | starts `waymo_to_points`, `merge_drive` and the three checks |
| `nvcc.sh` | The one place for nvcc flags: sm_75 + sm_89, `-fmad=false`, `-ffp-contract=off`, `-L/opt/pytorch/cuda/lib` | `run.py`, `tests/run_gpu.sh` (both in production), the experiments, history |
| `README.md` | The two pipelines and how to run them | — |
| `waymo_to_points.cu` | Step 7: one range image → one frame's dots, vehicle frame (motion compensated unless `--no-compensation`) | `adapters/waymo_frame.h`, `launch.cuh`, `pointcloud.h`; `run.py <segment> --frame F` |
| `merge_drive.cu` | Steps 8–10: every frame → one world-frame cloud; `--static` drops moving objects, `--color` colours from photos | `adapters/*`, `launch.cuh`, `moving_objects.h`, `photo.h`, `pointcloud.h`; `run.py --merge` |
| `check_held_out.cu` | Step 8 check: frame K's dots as a 360 depth picture from frame F's sensor vs F's ranges | `launch.cuh` (`panoDepthGPU`), `moving_objects.h`, `adapters/*`; `run.py --check F --against K` |
| `check_points_in_boxes.cu` | Step 9 check: our dots per Waymo box vs Waymo's count, mirrored-box control | `geometry.h` (`insideObjectBox`), `adapters/waymo_frame.h`; `run.py --count-check` |
| `check_camera_pixels.cu` | Step 10 check: our pixel per dot vs Waymo's `lidar_camera_projection` | `geometry.h` (`cameraToPixel`), `photo.h`, `adapters/waymo_frame.h`; `run.py --pixel-check F` |
| `build_ground.cu` | A cloud → its ground file: lowest dot per 10 cm cell (GPU), then cleaned and smoothed (CPU); optionally also the cloud without its ground dots | `launch.cuh` (`fillHeightGridGPU`), `ground.h`, `groundfile.h`, `pointcloud.h` |
| `viewer.cu` | Pipeline 2: the viewer's drawing program, a line protocol on stdin/stdout (described at its top); `--ground <file>` also draws build_ground's solid ground, `--walk` keeps the camera at eye height above it | `geometry.h` (`CameraModel`, `setPose`, `Packed`, `Pose`, `applyMove`), `kernels.cuh` (`colorKernel`, `groundMeshKernel`, `resolveKernel`), `ground.h`, `groundfile.h`, `pointcloud.h`, `launch.cuh` (`CHECK`); started by `viewer/server.py` and `viewer/replay.py` |

### production/generic/ (no Waymo knowledge)

| File | What | Included by |
| --- | --- | --- |
| `cpu_and_gpu.h` | The `HD` macro | `geometry.h` |
| `point.h`, `color.h` | `Point` (x, y, z), `Color` (r, g, b), written straight to disk | almost everything |
| `geometry.h` | All CPU + GPU math, by step: `Transform`, `applyTransform`, `setPose` (1), glued depth + dot number (2), `Pose`/`applyMove` (3), pano (4), unprojection (7), compose/invert (8), boxes (9), `CameraModel` (lens + `toCamera`) and camera pixel (10), `HeightGrid`/`cellOf`, ground heights and the ground mesh's triangle math | kernels, launch, adapters, every program, most tests |
| `kernels.cuh` | Every kernel: `colorKernel`, `resolveKernel` (2), `panoDepthKernel` (4), `rangeToVehicleKernel` (7), `applyTransformsKernel` (8), `dropInObjectBoxesKernel` (9), `colorFromPhotoKernel` (10), `fillHeightGridKernel`, `groundMeshKernel` | `launch.cuh`, `viewer.cu`, GPU tests |
| `launch.cuh` | Host functions that copy in, launch a kernel and copy back (`rangeToVehicleGPU`, `applyTransformsGPU`, ...), and `CHECK` | every production program, GPU tests |
| `range_image.h` | `SensorModel` (fixed for a drive), `RangeFrame` (one per frame) | `launch.cuh`, `adapters/waymo_frame.h` |
| `ground.h` | Host only: a filled height grid → ground heights, colours and quads (`gridOverCloud`, `groundFromCells`, `groundQuads`, `groundRoughness`) | `build_ground.cu`, `viewer.cu`, `tests/test_ground.cpp`, `tests/test_ground_mesh_kernel.cu` |
| `groundfile.h` | Read and write the `PWGROUND1` ground file | `build_ground.cu`, `viewer.cu`, `tests/test_ground.cpp` |
| `moving_objects.h` | Step 9, host only: `findMovingObjects`, `keepMovingBoxes`, `movingObjectMinTravel` | `adapters/waymo_frame.h`, `merge_drive.cu`, `check_held_out.cu`, `tests/test_moving_objects.cpp` |
| `pano_cpu.h` | Step 4, host only: `panoDepthCPU`, the CPU 360 depth picture | `tests/test_pano.cpp` |
| `photo.h` | Step 10: `Photo`, `ReferencePixel` | `launch.cuh`, `adapters/waymo_frame.h`, `merge_drive.cu`, `check_camera_pixels.cu` |
| `pointcloud.h` | Read and write the `PWSCENE1` point-cloud file | `waymo_to_points.cu`, `merge_drive.cu`, `viewer.cu` |

### production/adapters/ (the only code that knows Waymo)

| File | What | Included by |
| --- | --- | --- |
| `waymo_adapter.h` | Waymo numbers → ours: tilt per row, turn per column, mount, vehicle → world pose, per-box pose, boxes, camera model, motion compensation (`waymoCaptureToFrameVehicle`; `waymoFrameVehicleToCamera` exists, unused) | `waymo_frame.h`, `merge_drive.cu`, `check_held_out.cu`, the Waymo and motion-compensation tests |
| `waymo_frame.h` | Loaders, the only way into Waymo data: sensor, frame, poses, moving-object boxes, cameras, photos, Waymo's pixels, compensation (`loadWaymoPhotoCameras` exists, unused) | every production program, GPU tests |

### production/waymo/ (stage 1: Parquet → .bin)

| File | What |
| --- | --- |
| `convert.py` | Converts one segment: range images, per-box poses, calibration, poses, boxes, cameras, photos, Waymo's pixels |
| `wod_tables.py` | Names and paths of the Waymo v2 tables |
| `inspect_segment.py` | Prints what is really in a segment |
| `waymofile.h` | C++ readers for every file `convert.py` writes |
| `DATA_FORMAT.md` | What Waymo stores, and the byte layout `convert.py` writes |
| `requirements.txt` | Packages for the converter (covered by the top-level one) |

### production/viewer/ (the viewer's web side)

| File | What | Connects to |
| --- | --- | --- |
| `server.py` | Web server: page keys in, JPEG out; binds 127.0.0.1 | starts `build/viewer`; serves `index.html` |
| `index.html` | The page at `http://localhost:<port>`: keys, picture, timings | talks to `server.py` |
| `replay.py` | Scripted 10 s walk: `walk.mp4`, `walk_timing.csv`, `walk_timing.png` | starts `build/viewer` |

### production/tests/

CPU tests, `production/tests/run.sh` (g++, from `production/`, binaries in `build/tests/`):

| File | Tests |
| --- | --- |
| `test_camera.cpp` | `setPose` and `applyTransform` (step 1) |
| `test_pack.cpp` | `packDepthIndex`, `unpackDepth`, `unpackIndex` (step 2) |
| `test_pano.cpp` | `sensorToPano`, `panoDepthCPU` (step 4) |
| `test_transforms.cpp` | `composeTransforms`, `invertTransform` (step 8) |
| `test_waymo_pose_per_box.cpp` | `waymoVehicleToWorldPerBox` (step 8) |
| `test_inside_object_box.cpp` | `insideObjectBox` (step 9) |
| `test_waymo_box.cpp` | `waymoBoxToObjectBox` (step 9) |
| `test_moving_objects.cpp` | `findMovingObjects`, `keepMovingBoxes` (step 9) |
| `test_camera_pixel.cpp` | `cameraToPixel` (step 10) |
| `test_waymo_camera.cpp` | `waymoCameraModel` (step 10) |
| `test_motion_compensation.cpp` | `waymoCaptureToFrameVehicle` and friends |

GPU tests, `production/tests/run_gpu.sh`:

| File | Tests |
| --- | --- |
| `test_color_kernel.cu` | `colorKernel` + `resolveKernel` vs the same passes on the CPU (step 2), the 1 m viewer near limit |
| `test_fill_height_grid_kernel.cu` | `fillHeightGridKernel` vs the same fill on the CPU |
| `test_ground_mesh_kernel.cu` | `groundMeshKernel` (with `colorKernel`) vs the same drawing on the CPU |
| `test_height_grid.cpp`, `test_ground.cpp` | CPU: `cellOf`; `ground.h`'s stages, smoothing and quads, `groundYAt`, the ground file |
| `test_range_to_vehicle_kernel.cu` | `rangeToVehicleKernel` |
| `test_range_to_vehicle_gpu.cu` | `rangeToVehicleGPU` |
| `test_apply_transforms_kernel.cu` | `applyTransformsKernel` |
| `test_drop_in_object_boxes_kernel.cu` | `dropInObjectBoxesKernel` (reads `data/10023947602400723454_1120_000_1140_000`) |
| `test_color_from_photo_kernel.cu` | `colorFromPhotoKernel` (same data) |

Not tested inside production: `panoDepthKernel` against `panoDepthCPU`
(that check was `history/src/pano.cu`).

## experiments/gsplat/ (frozen)

See its `README.md`. `run_export.py` (the old `run.py --merge --seen`,
`--export`, `--pixel-check --distort`), `merge_drive_seen.cu` and
`check_camera_pixels_distort.cu` (copies of today's production programs with
the step 11 flags), `export_cameras.cu`, `lens.h`, `seenfile.h`, the Python
export, scoring and render scripts, `score_segments.py`, `tests/`.
Outside the repo: `~/venvs/gsplat312`, `~/venvs/gsplat`, `~/tools/gsplat/`.

## experiments/fill/ (tried and set aside)

Depth-aware pull-push hole filling for the viewer: `fill.h`, `fill_kernels.cuh`,
`viewer_fill.cu`, `tests/`, `run.sh`. See its `README.md`. Runs through
production's server with `--extra <levels>`.

## experiments/realplace/ (parked)

USGS aerial lidar in the viewer, plus a pipeline that adds walls and paints
them. Its own `README.md`. Its C++ uses `history/src/` headers
(`-Ihistory/src`).

## history/

See its `README.md`. `src/` (synthetic scene, bench, step 0, pano, first
range → dots), `io/waymo/` and `waymo/` (first Waymo reader and converter),
`notebooks/` (Colab), `tests/` (`test_rangepoints.cpp`),
`production_1eb4124/generic/` (frozen production headers it includes).

## Outside the repo

| Path | What |
| --- | --- |
| `~/venvs/pointwalk` | Main Python env; its activate script puts nvcc on PATH |
| `~/data/waymo/` | Converted segments (`production/data` points here) and `raw/` Parquet |
| `~/data/pointwalk_out/` | Production output per segment (`production/output` points here); `experiments/gsplat/` holds the experiment's output |
| `build/` (repo top, ignored) | Old dev programs and outputs from before 2026-12-04 |
