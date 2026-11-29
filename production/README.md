# production

Builds a point cloud from Waymo lidar data, on the GPU.

## Pipeline

| Stage | What | File |
| --- | --- | --- |
| 1 | Waymo Parquet -> plain `.bin` files (once per segment) | `waymo/convert.py` |
| 2 | Read one range image and the calibration; ranges, grey from intensity | `waymo/waymofile.h`, `adapters/waymo_frame.h` |
| 3 | Calibration -> a tilt per row, a turn per column, the mount | `adapters/waymo_adapter.h` |
| 4 | Range image -> one dot per box, in the vehicle frame (GPU) | `generic/launch.cuh`, `generic/kernels.cuh`, `generic/geometry.h` |
| 5 | Drop empty boxes, write the point cloud | `generic/pointcloud.h` |
| 6 | Every frame: the pose -> vehicleToWorld (re-centred), dots -> world frame (GPU), merge | `adapters/waymo_adapter.h`, `generic/launch.cuh`, `merge_drive.cu` |
| 6a | With `--static`: before stage 6, drop the dots inside the boxes of objects that move during the drive (vehicle frame, GPU) | `adapters/waymo_frame.h`, `generic/moving_objects.h`, `generic/launch.cuh`, `generic/kernels.cuh` |

Stages 2 to 5 are `waymo_to_points.cu`, normally started by `run.py`.
Stage 6 is `merge_drive.cu` (`run.py --merge`). World origin: frame 0's
vehicle position, so every dot stays near 0 where floats are fine.
The adapter (stage 3) runs on the CPU, once per laser.

## Run

```sh
source ~/venvs/pointwalk/bin/activate

# Stage 1: convert a segment into data/<segment>/ (needs a Google login for gs://)
python production/waymo/convert.py --input gs://waymo_open_dataset_v_2_0_1/training \
    --segment <segment> --out production/data/<segment> [--frames N]

# Stages 2 to 5: list the converted segments, then build one frame
python production/run.py
python production/run.py <segment> [--frame F] [--laser L]

# Stage 6: merge every converted frame of the top laser, world frame
python production/run.py <segment> --merge [--hold F]

# Step 8 check: frame K's dots, drawn from frame F's sensor, against F's ranges
python production/run.py <segment> --check F --against K

# Step 9: the merged drive without moving objects; the step 8 check with the
# drop in both frames; the points-in-box count check (with its mirrored control)
python production/run.py <segment> --merge --static
python production/run.py <segment> --check F --against K --static
python production/run.py <segment> --count-check

# Step 10: colour from the photos; the pixel check (step 11: --distort puts our
# pixel through the lens distortion first)
python production/run.py <segment> --merge --static --color
python production/run.py <segment> --pixel-check 150 [--distort]

# Step 11: trainer input (gsplat, COLMAP layout) and the export check, then train.
# --seen also writes <cloud>_seen.bin (1 byte per dot); --export needs it.
# The trainer runs in its own env (~/venvs/gsplat312, Python 3.12) from
# ~/tools/gsplat/examples (gsplat 1.5.3); run it inside tmux (about 30 min).
python production/run.py <segment> --merge --static --color --seen
python production/run.py <segment> --export
source ~/venvs/pointwalk/bin/activate && source ~/venvs/gsplat312/bin/activate
cd ~/tools/gsplat/examples && python simple_trainer.py default \
    --data-dir <repo>/production/output/<segment>/gsplat --data-factor 1 \
    --result-dir <repo>/production/output/<segment>/gsplat_run1 --test-every 8 \
    --disable-viewer --disable-video
python simple_viewer.py --ckpt <result dir>/ckpts/ckpt_29999_rank0.pt --port 8080

# Look at a result (from the repo root; VS Code forwards the port,
# open http://localhost:8000 on the Mac)
tools/nvcc.sh src/viewer.cu -o build/viewer
python viewer/server.py --renderer build/viewer --scene production/output/<segment>/<segment>_world.bin --port 8000
```

- `--frames N` converts frames 0 to N - 1. Frame numbers start at 0.
- `--laser` defaults to 1, the top laser. Lasers 2 to 5 are not supported yet.
- Output: `output/<segment>/frameFFFF_laserL_vehicle.bin`; with `--merge`,
  `output/<segment>/<segment>_world.bin` (`_static` added with `--static`,
  `_holdFFFF` with `--hold`).
- Moving: an object's box centre, in the world frame, gets more than
  `movingObjectMinTravel` (0.5 m) from its first centre. Boxes grow by
  `objectBoxMargin` (0.2 m). Known limit: dots are in the vehicle frame at
  their capture time, boxes at the frame instant (gap up to speed x 0.1 s).
- Compiler flags: `tools/nvcc.sh` (one place for every nvcc build).
- `data/` and `output/` are links to `~/data/waymo` and `~/data/pointwalk_out`.
