# scene-viz

A learning project: a point-cloud scene visualizer in CUDA. It starts from a
synthetic scene (floor + sphere) rendered to a depth image with a z-buffer on
both CPU and GPU, and grows toward a walkable scene built from aerial lidar,
aerial imagery and 360 panoramas.

## Layout

| Path | Contents |
| --- | --- |
| `src/` | CUDA sources (`.cu`) and shared C++ headers |
| `tests/` | CPU-only tests, compiled locally with `g++` |
| `viewer/` | The viewer's web server (`server.py`), its page (`index.html`), and the scripted walk (`replay.py`) |
| `notebooks/launcher.ipynb` | One Colab cell: clone or pull, compile, run, display |
| `notebooks/viewer.ipynb` | One Colab cell: compile, start the viewer, show its page |
| `notebooks/replay.ipynb` | One Colab cell: play a fixed walk on the GPU machine, show a video and a timing chart |

## Running

GPU code runs on Google Colab (T4), not locally.

1. Commit and push to the `dev` branch.
2. Open `notebooks/launcher.ipynb` in Colab with a T4 GPU runtime.
3. Run the single cell. It pulls `dev`, compiles each program in `src/` and
   runs it from `build/`.

## Walking around

Open `notebooks/viewer.ipynb` in Colab (T4) and run its cell. It compiles
`src/viewer.cu`, starts it behind a small web server, and shows a page: click
the picture, then use W A S D, Q E and the arrow keys. How a key press changes
the camera is `applyMove` in `src/move.h`.

Compile with `tools/nvcc.sh <file.cu> -o <program>`; it holds every flag:
`-O2 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_89,code=sm_89
-fmad=false -Xcompiler -ffp-contract=off`. The two `-gencode` build machine
code for a Tesla T4 (sm_75) and an NVIDIA L40S (sm_89). The last two stop the
GPU and the CPU side from fusing multiply-add, which keeps CPU and GPU results
identical bit for bit.

## Branches

`dev` holds work in progress. `main` only moves when a step's check passes.
