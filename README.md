# pointwalk

A learning project: a point-cloud scene visualizer in CUDA. Waymo lidar and
camera data become one coloured point cloud of a whole drive, and a GPU
viewer lets you walk through it from a web page.

## Layout

| Path | What |
| --- | --- |
| `production/` | The project: lidar + camera → 3D point cloud, and 3D → 2D viewer. Stands alone: its own build script, tests and viewer server. See `production/README.md` |
| `experiments/gsplat/` | Gaussian splatting with gsplat as a black box (frozen). Uses production; production does not use it |
| `experiments/realplace/` | USGS aerial lidar side experiment (parked) |
| `history/` | Steps 0–7 as first written: synthetic scene, first renderer, first Waymo reader, Colab notebooks |
| `requirements.txt` | The Python env (`~/venvs/pointwalk`) |

## Quick start

```sh
source ~/venvs/pointwalk/bin/activate
python production/run.py <segment> --merge --static --color
production/nvcc.sh production/replay/viewer.cu -o production/build/viewer
python production/replay/server.py --renderer production/build/viewer \
    --scene production/output/<segment>/<segment>_world_static_color.bin --port 8000
```

Open `http://localhost:8000`, click the picture, then W A S D, Q E and the
arrow keys.

## Branches

`dev` holds work in progress. `main` only moves when a step's check passes.
