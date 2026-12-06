# production

Two pipelines, on the GPU, with nothing from outside this folder:

1. **Lidar + camera → 3D point cloud**: Waymo data → one coloured point cloud
   of a whole drive, in the world frame.
2. **3D point cloud → 2D picture**: the viewer, walked through from a web page.

## Layout

| Path | What |
| --- | --- |
| `waymo/` | Stage 1: `convert.py` (Parquet → plain `.bin` files), `waymofile.h` (reads them), `inspect_segment.py`, `wod_tables.py`, `DATA_FORMAT.md` |
| `adapters/` | The only code that knows Waymo: `waymo_adapter.h` (Waymo numbers → ours), `waymo_frame.h` (the loaders) |
| `generic/` | No Waymo knowledge. `geometry.h` (all CPU + GPU math, by step), `kernels.cuh` (every kernel), `launch.cuh` (host functions that run a kernel, `CHECK`), `point.h`, `color.h`, `pointcloud.h` (the cloud file), `range_image.h`, `photo.h`, `moving_objects.h`, `ground.h` and `pano_cpu.h` (host only), `groundfile.h` (the ground file) |
| `*.cu` | Programs: `waymo_to_points`, `merge_drive` (pipeline 1), and the checks `check_held_out`, `check_points_in_boxes`, `check_camera_pixels` |
| `replay/` | The replay viewer (pipeline 2): `viewer.cu` (the drawing program), `server.py` (page keys in, JPEG out), `index.html`, `replay.py` (scripted walk with timings) |
| `sim/` | The sim, no drawing: `paths.h` (positions as metres along a recorded path), `collisions.cu` (which boxes touch in an objects file); it reads and writes objects files, which the replay viewer shows |
| `tests/` | CPU tests (`run.sh`, g++) and GPU tests (`run_gpu.sh`) |
| `run.py` | Pipeline 1's driver: compiles what is out of date, runs a program |
| `nvcc.sh` | The one place for nvcc flags |
| `data/`, `output/` | Links to `~/data/waymo` and `~/data/pointwalk_out` (git-ignored) |
| `build/` | Compiled programs and tests (git-ignored) |

## Pipeline 1: lidar + camera → point cloud

| Stage | What | File |
| --- | --- | --- |
| 1 | Waymo Parquet → plain `.bin` files (once per segment) | `waymo/convert.py` |
| 2 | Read one range image and the calibration; ranges, grey from intensity | `waymo/waymofile.h`, `adapters/waymo_frame.h` |
| 3 | Calibration → a tilt per row, a turn per column, the mount | `adapters/waymo_adapter.h` |
| 4 | Range image → one dot per box, in the vehicle frame (GPU, step 7) | `generic/launch.cuh`, `generic/kernels.cuh`, `generic/geometry.h` |
| 4a | Motion compensation (default): each dot from the vehicle frame when it was measured to the frame instant (GPU) | `adapters/waymo_adapter.h`, `adapters/waymo_frame.h`, `applyTransformsGPU` |
| 5 | Drop empty boxes, write the point cloud | `generic/pointcloud.h` |
| 6 | Every frame: pose → vehicleToWorld (re-centred), dots → world frame (GPU, step 8), merge | `merge_drive.cu` |
| 6a | `--static`: drop the dots inside the boxes of objects that move (GPU, step 9) | `generic/moving_objects.h`, `dropInObjectBoxesKernel` |
| 6b | `--color`: colour each dot from that frame's photos (GPU, step 10) | `colorFromPhotoKernel` |

World origin: frame 0's vehicle position, so every dot stays near 0 where
floats are fine. Axes in every frame: x right, y down, z forward.

## Pipeline 2: point cloud → picture (the viewer)

`replay/viewer.cu` loads a cloud onto the GPU once, then for every line on stdin
(five move amounts, see `applyMove`) draws one 640 × 480 picture in two passes:
`colorKernel` keeps the nearest dot per pixel (depth and dot number glued into
one 64-bit note, `atomicMin`), `resolveKernel` paints each pixel that dot's
colour. `replay/server.py` drives it and serves the page.

With `--ground <ground file>` the viewer also draws a solid ground, and with
`--walk` its camera stays 1.7 m above that ground (`groundYAt`). `build_ground.cu`
makes the file from a cloud: `fillHeightGridKernel` keeps the lowest dot of every
10 cm cell of a grid over world x-z, and `generic/ground.h` cleans the cells
(strays, cars and bushes out, holes filled, islands removed, heights smoothed
without crossing curbs). For every picture `groundMeshKernel` draws two triangles
per square of four neighbouring cells into the same notes as the dots.

```sh
production/nvcc.sh production/build_ground.cu -o production/build/build_ground
production/build/build_ground <cloud.bin> <ground.bin> [<cloud without ground dots.bin>]
python production/replay/server.py --renderer production/build/viewer --scene <cloud.bin> --ground <ground.bin> [--walk] --port 8000
```

## Run

```sh
source ~/venvs/pointwalk/bin/activate

# Stage 1: convert a segment (needs a Google login for gs://)
python production/waymo/convert.py --input gs://waymo_open_dataset_v_2_0_1/training \
    --segment <segment> --out production/data/<segment> [--frames N]

# Pipeline 1
python production/run.py                                   # list converted segments
python production/run.py <segment> [--frame F] [--laser L] # one frame, vehicle frame
python production/run.py <segment> --merge [--hold F]      # whole drive, world frame
python production/run.py <segment> --merge --static --color

# Checks
python production/run.py <segment> --check F --against K [--static]   # step 8
python production/run.py <segment> --count-check                      # step 9
python production/run.py <segment> --pixel-check 150                  # step 10
# any of them with --no-compensation: as before 2026-11-29

# Pipeline 2: look at a cloud (VS Code forwards the port; open http://localhost:8000 on the Mac;
# a server started inside tmux needs the port added by hand in the Ports panel)
production/nvcc.sh production/replay/viewer.cu -o production/build/viewer
python production/replay/server.py --renderer production/build/viewer \
    --scene production/output/<segment>/<segment>_world_static_color.bin --port 8000

# Tests
production/tests/run.sh       # CPU, no GPU needed
production/tests/run_gpu.sh   # GPU; two tests read data/10023947602400723454_1120_000_1140_000
```

- `--frames N` converts frames 0 to N - 1. Frame numbers start at 0.
- `--laser` defaults to 1, the top laser. Lasers 2 to 5 are not supported yet.
- Output: `output/<segment>/frameFFFF_laserL_vehicle.bin`; with `--merge`,
  `output/<segment>/<segment>_world.bin` (`_static`, `_color`, `_holdFFFF`
  added by the flags).
- Moving: an object's box centre, in the world frame, gets more than
  `movingObjectMinTravel` (0.5 m) from its first centre. Boxes grow by
  `objectBoxMargin` (0.2 m).
- Step 10 colours the raw dots (vehicle frame at capture time) with the mount
  alone, before motion compensation.
- Compiler flags: `nvcc.sh`: sm_75 (Tesla T4) and sm_89 (NVIDIA L40S),
  `-fmad=false` and `-Xcompiler -ffp-contract=off` so CPU and GPU match bit
  for bit.
