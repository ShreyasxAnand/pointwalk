# history

Steps 0–7 as first written (the "dev" half of the repo until 2026-12-04),
kept so they stay readable. Nothing outside this folder uses it, except the
parked `experiments/realplace/` (it includes `history/src/` headers).

The viewer program, its math (setPose, pack, applyMove, colorKernel,
resolveKernel), the 360 CPU reference and their tests moved on into
`production/` on 2026-12-04; the copies here are the older ones.

| Path | What |
| --- | --- |
| `src/` | Synthetic floor + ball (`project.cu`, steps 1–2), `bench.cu`, `step0.cu`, 360 picture with GPU vs CPU (`pano.cu`, step 4), first range image → dots (`range_to_points.cu`, step 7), and their headers |
| `io/waymo/`, `waymo/` | The step 6–7 Waymo readers and converter (range, calibration, poses only). `production/waymo/` and `production/adapters/` are the newer copies |
| `notebooks/` | Colab notebooks, retired on 2026-11-28 |
| `tests/` | `test_rangepoints.cpp` and `run.sh` (g++, `-Isrc`) |
| `production_1eb4124/generic/` | Frozen copies of the five production headers that `src/` included (`point.h`, `color.h`, `geometry.h`, `cpu_and_gpu.h`, `kernels.cuh`), as they were at commit 1eb4124, so later changes to production cannot break this folder |

Build and run, from the repo root:

```sh
source ~/venvs/pointwalk/bin/activate
history/tests/run.sh
mkdir -p history/build
production/nvcc.sh history/src/project.cu -o history/build/project
cd history/build && ./project && cd -      # writes scene.bin, color.ppm, depth.pgm, ...
```

`pano` reads the `scene.bin` that `project` writes; `range_to_points` reads a
folder written by `waymo/convert.py`.
