# pointwalk

A learning project: a point-cloud scene visualizer in CUDA. Waymo lidar and
camera data become one coloured point cloud of a whole drive, and a GPU
viewer lets you walk through it from a web page.

## The 3D view against the real camera

Each clip is 10 seconds of one Waymo drive, with three panels in step:

- **Left:** the point cloud, drawn by the viewer from the position and lens
  of the Waymo car's front camera. The wire boxes are Waymo's labelled
  objects; each one is its own layer, split out of the cloud.
- **Middle:** the real photo from that camera at the same moment.
- **Right:** the top-down map: the ground, every object as a box, and the
  Waymo car in red with its field of view.

Nothing in the left panel comes from the middle one at display time. The
cloud is built once from the whole drive's lidar, coloured from the photos,
and then drawn from any viewpoint. Here the viewpoint is the camera's own,
so the two panels can be compared directly.

### A city intersection

<img width="768" height="192" alt="3D view, real photo and map at a city intersection" src="https://github.com/user-attachments/assets/dfa3b10a-52c9-4298-bf75-6f54a94f2f3e" />

The Waymo car turns right through a busy intersection and drives down a
street of parked cars. The scene has 257 labelled objects, 32 of them moving
vehicles.

What to look for:

- The lane lines and road markings are in the same place in both views.
- The parked cars on the left line up one for one.
- The orange boxes on the right pavement are pedestrians. They are in the
  photo too, but have few lidar dots, so the box is easier to see than the
  person.

### A residential street

<img width="768" height="192" alt="3D view, real photo and map on a residential street" src="https://github.com/user-attachments/assets/e3ecde5e-685c-4335-8905-4d5c4b413c1f" />

The Waymo car follows a cement mixer along a quiet street. The scene has 101
labelled objects, 27 of them moving vehicles.

What to look for:

- The mixer stays the same size and in the same place in both views for the
  whole clip, so its distance and direction are right.
- The kerb, the lawn and the parked cars on the left match the photo.
- Two parked cars on the right have red boxes: their labelled boxes overlap,
  which the collision test reports.

### Where the views differ

- Buildings above a few metres and the tops of trees are thin or missing:
  few lidar dots land there.
- Dots that no camera saw have no photo colour and are drawn grey.
- The 3D view is 640 pixels wide; the photo is 1920.

## Any viewpoint: flying over the intersection

<img width="432" height="324" alt="The camera circles above the city intersection while the traffic plays" src="https://github.com/user-attachments/assets/ca6d2534-5bf1-4125-bd10-52a0ef6de880" />

The camera circles 9 m above the city intersection while ten seconds of
traffic play. No sensor on the car ever saw the scene from here: the picture
is drawn from the 3D cloud alone.

What to look for:

- Lane arrows, crossings and building fronts stay in place as the camera
  moves, so the dots from about 200 separate lidar sweeps sit in one
  consistent world.
- The cars move on their own paths while the street stays still: each object
  is a separate layer from the background and the ground.
- The white holes are places no lidar dot landed, such as roofs and anything
  behind a wall. Cars seen only from behind are grey, because no camera
  photographed them.

## Changing the recording: a pedestrian steps into the road

The scene is not only replayed. Each object has its own path, a path can be
edited, and the Waymo car can be driven by a car-following model instead of
its recording.

<img width="768" height="192" alt="Recorded drive, edited drive and map: a pedestrian steps into the road and the Waymo car stops" src="https://github.com/user-attachments/assets/4f52cf15-a17b-4a5a-a0da-4ea74fd8200e" />

Ten seconds of the city intersection scene, three panels in step:

- **Left:** the recorded drive. The pedestrian in the red box stands on the
  right pavement and the Waymo car drives past at about 6.5 m/s.
- **Middle:** the edited run from the same camera. The pedestrian's path was
  moved so they run 4.6 m into the lane and stay there. The Waymo car brakes
  and stops behind them.
- **Right:** the map of the edited run.

Only two things differ between the panels: the pedestrian's path, and the
Waymo car's reaction to it. Every other object replays its recording.

The Waymo car's speed in metres per second, every half second from the
moment the pedestrian starts to move:

| | | | | | | | | | | | | | | | | |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Recorded | 6.0 | 6.3 | 6.5 | 6.7 | 6.7 | 6.6 | 6.4 | 6.4 | 6.5 | 6.7 | 6.8 | 6.9 | 7.0 | 7.1 | 7.3 | 7.4 |
| Edited | 6.0 | 6.3 | 6.4 | 6.0 | 5.4 | 4.7 | 3.9 | 3.2 | 2.5 | 1.9 | 1.4 | 1.0 | 0.7 | 0.5 | 0.3 | 0.2 |

The car stops with its centre 5.3 m from the pedestrian's and never gets
closer. No boxes touch.

How it works:

- The car follows its own recorded path, as a distance along it.
- At each step it sweeps its own box forward along that path and finds the
  first object the box would touch. That object is its leader.
- The Intelligent Driver Model turns the gap to the leader, the car's speed
  and the leader's speed into an acceleration. With no leader the car
  drives at its recorded speed.

The pedestrian's dots are thin because a walking person changes shape, so
only the lidar dots of one moment are drawn at a time. Cars are drawn from
every moment at once and look solid.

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
