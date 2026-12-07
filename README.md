<h1 align="center">pointwalk</h1>

<p align="center">
  <b>Any lidar → walkable 3D scene → driving sim</b><br>
  Zero C/C++ libraries! I wrote the rendering and sim engine with<br>
  standard C++ and CUDA kernels written from scratch.
</p>

<table>
  <tr><td colspan="3"><img width="980" alt="Recorded drive, edited drive and map: a pedestrian runs into the road and the car reacts!" src="https://github.com/user-attachments/assets/4f52cf15-a17b-4a5a-a0da-4ea74fd8200e" /></td></tr>
  <tr>
    <td width="37.5%" align="center"><b>Recorded drive</b><br>the pedestrian stays on the pavement, car continues driving</td>
    <td width="37.5%" align="center"><b>Edited drive</b><br>Make the pedestrian run into the road, sim car brakes and stops!</td>
    <td width="25%" align="center"><b>Map</b><br>of the edited drive</td>
  </tr>
</table>

I took raw Waymo lidar + camera recordings and built a coloured 3D scene you can walk around in. About 200 lidar sweeps get corrected for the car's own motion and merged into one cloud of 30 million dots, and every dot is coloured by projecting it into the 5 camera photos. Then I split the cloud into layers: a meshed ground, every labelled object with its own dots and path, and the static background. That gives a world state I can replay on a clock, drawn on the GPU in about 2 ms a picture.

On top of that I made a simple driving sim where you can drag any vehicle/pedestrian's path somewhere new, and the cars use a simple IDM to slow down for anything in front of them. My next steps are to create very realistic pedestrian/driving behavior and try training an AV software on purely data from my own sim.


This started as a project to learn CUDA and kept growing because of my
interest in autonomous vehicles!

## The 3D view matches the real camera

<table>
  <tr><td colspan="3"><img width="980" alt="3D view, real photo and map at a city intersection" src="https://github.com/user-attachments/assets/dfa3b10a-52c9-4298-bf75-6f54a94f2f3e" /></td></tr>
  <tr>
    <td width="37.5%" align="center"><b>My point cloud</b><br>drawn from the front camera's position and lens</td>
    <td width="37.5%" align="center"><b>Real photo</b><br>from that camera at the same moment</td>
    <td width="25%" align="center"><b>Map</b></td>
  </tr>
</table>

The point cloud view is drawn from the same position and lens as the real Waymo camera and shown side by side. The two match frame for frame, which helps confirm that the geometry, colours and object paths are right.

## It's real 3D, you can walk/fly anywhere!

<p align="center">
  <img width="640" alt="The camera circles above the city intersection while the traffic plays" src="https://github.com/user-attachments/assets/ca6d2534-5bf1-4125-bd10-52a0ef6de880" />
</p>

<p align="center">
  The camera circles 9 m above the intersection while the traffic plays.<br>
  No sensor on the car ever saw the scene from up here.
</p>

## What it does

- **Lidar -> 3D.** Each lidar sweep becomes dots in 3D. I correct for the
  car moving during the sweep and put every sweep in one world frame. ~200
  sweeps give one cloud of about 30 million dots.
- **Colour.** Each dot gets projected into the 5 camera photos and takes
  the colour of the pixel it lands on.
- **GPU viewer.** Two kernels per picture. The first packs (depth, dot
  index) into one 64-bit number and keeps the nearest dot per pixel with
  `atomicMin`. The second turns the winners into colours. A small web page
  shows the pictures and sends key presses back.
- **Layers.** The cloud is split into ground (a mesh from a height grid),
  objects (one per Waymo label box, each with its own dots and path), and
  background (everything else).
- **Sim.** Objects replay their recorded paths on a clock. You drag a path
  on the map to change it. Cars use a simple IDM (a car-following model):
  each one finds what's in front of it on its path and brakes for it.

## Numbers

Everything timed on one Tesla T4.

| What | Result |
| --- | --- |
| Draw 34.7 million dots, one 640x480 picture | 1.4 - 1.7 ms kernel time |
| Same scene, ground dots swapped for a mesh (865,929 quads) | 1.1 - 3.5 ms |
| Merge 199 lidar sweeps into one cloud (28M dots) | 2.6 s |
| Same but colouring every dot from 995 photos | 7.8 s |
| Same surface seen in two sweeps 0.1 s apart, after I place both in the world | 2.7 cm apart (median) |
| Same, sweeps taken 3.7 m apart | 4.9 cm apart (median) |
| Where I project a lidar dot in a 1920 px photo vs where Waymo does, car standing still | 1.6 px apart (median) |
| Dots I put in an object vs Waymo's count for that object | 0.94 of Waymo's (median, 1.0 = same) |

I check every GPU kernel against a slow CPU version of the same math:

| Check | Result |
| --- | --- |
| Depth picture, GPU vs CPU | 0 of 307,200 pixels differ |
| Dot colours, GPU vs CPU | 0 of 169,600 differ |
| Lidar range -> 3D -> back | 149,796 of 149,796 dots land in their own row and column |
| Lidar range -> 3D, GPU vs CPU | biggest difference 0.015 mm |
| Tesla T4 vs NVIDIA L40S | output files identical bit for bit |
| CPU tests | 536 checks pass |

To get 0 differences I had to turn off fused multiply-add on both sides
(`-fmad=false` for nvcc, `-ffp-contract=off` for g++). Otherwise the GPU
and CPU round differently and a few pixels flip.

## Pipeline

```mermaid
flowchart LR
  A[Waymo Parquet] --> B[Range images,<br>poses, photos]
  B --> C[Dots in the<br>vehicle frame]
  C --> D[Motion<br>compensation]
  D --> E[One world cloud<br>from ~200 sweeps]
  E --> F[Colour from<br>5 cameras]
  F --> G[Ground mesh]
  F --> H[Objects:<br>dots + path each]
  F --> I[Background]
  G --> J[GPU viewer<br>+ web page]
  H --> J
  I --> J
  H --> K[Sim: edit paths,<br>reactive cars]
  K --> J
```

## Generalization

The core math doesn't know anything about the Waymo dataset. Projection, the depth
test, merging sweeps, colouring, ground, objects and the sim all work on my
own types (a point, a transform, a camera model, a range image).

Everything Waymo-specific sits in two small places:

- `production/waymo/`: a converter from Waymo's Parquet to my own binary
  files
- `production/adapters/`: one adapter header that translates Waymo's axes,
  poses and calibration into mine, plus the loaders. It's the only code
  that knows which way Waymo's x, y, z point.

So the same pipeline can run on KITTI, nuScenes or any other lidar + camera
dataset by writing one more converter and adapter file. I've only run it on
Waymo so far, but I plan to try a really big scene on KITTI!

## Libraries

The C++/CUDA side only includes the C++ standard library and the CUDA
runtime. All the geometry, projection, depth test, ground mesh, collision
test and sim math is in the code in the repo.

Python is only used for glue:

- `pandas` / `pyarrow` to read Waymo's Parquet files and write my own
  binary format
- `Pillow` to make JPEGs for the web page
- Python's built-in `http.server` for the viewer server

`ffmpeg` made the GIFs. The page is plain HTML + JS, no framework.

The one exception is `experiments/gsplat/`, a side experiment that uses
gsplat and PyTorch. Nothing in the main project uses it.

## More detail on the clips

<details>
<summary><b>The clip at the top: how the edit and the reaction work</b></summary>

This is the clip at the top. 10 seconds of the city intersection scene.

- **Left:** the recording. The pedestrian in the red box is standing on the
  pavement and the Waymo car drives past at about 6.5 m/s.
- **Middle:** the edited run, same camera. I moved the pedestrian's path so
  they run 4.6 m into the lane and stay there. The car brakes and stops.
- **Right:** map of the edited run.

Only two things are different between left and middle: the pedestrian's
path, and how the Waymo car reacts. Everything else is just the recording.

Waymo car speed in m/s, every 0.5 s from when the pedestrian starts moving:

| | | | | | | | | | | | | | | | | |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Recorded | 6.0 | 6.3 | 6.5 | 6.7 | 6.7 | 6.6 | 6.4 | 6.4 | 6.5 | 6.7 | 6.8 | 6.9 | 7.0 | 7.1 | 7.3 | 7.4 |
| Edited | 6.0 | 6.3 | 6.4 | 6.0 | 5.4 | 4.7 | 3.9 | 3.2 | 2.5 | 1.9 | 1.4 | 1.0 | 0.7 | 0.5 | 0.3 | 0.2 |

It stops 5.3 m from the pedestrian (centre to centre) and the boxes never
touch.

How the reaction works:

- The car stays on its own recorded path. Its position is just a distance
  along that path.
- Each step it slides its own box forward along the path and finds the
  first thing the box would hit. That's its leader.
- IDM (Intelligent Driver Model) takes the gap, the car's speed and the
  leader's speed and gives an acceleration. No leader = drive at the
  recorded speed.

The pedestrian looks thin because people change shape when they walk, so I
only draw the dots from one moment at a time. Cars are rigid so all their
dots from every sweep are stacked, which is why they look solid.

</details>

<details>
<summary><b>Camera comparison: what to look for, and a second scene</b></summary>

**City intersection**

The car turns right through a busy intersection, then drives down a street
of parked cars. 257 labelled objects, 32 of them moving vehicles.

- Lane lines and road markings are in the same place in both.
- The parked cars on the left match one for one.
- Orange boxes on the right pavement are pedestrians. They're in the photo
  too but have very few lidar dots, so the box is easier to see than the
  person.

**Residential street (a second scene)**

<table>
  <tr><td colspan="3"><img width="980" alt="3D view, real photo and map on a residential street" src="https://github.com/user-attachments/assets/e3ecde5e-685c-4335-8905-4d5c4b413c1f" /></td></tr>
  <tr>
    <td width="37.5%" align="center"><b>My point cloud</b></td>
    <td width="37.5%" align="center"><b>Real photo</b></td>
    <td width="25%" align="center"><b>Map</b></td>
  </tr>
</table>

The car follows a cement mixer down a quiet street. 101 labelled objects,
27 moving vehicles.

- The mixer stays the same size and position in both views the whole clip,
  so distance and direction are right.
- Kerb, lawn and parked cars on the left match the photo.
- Two parked cars on the right have red boxes: Waymo's boxes for them
  overlap, and my collision test flags that.

</details>

<details>
<summary><b>Flying over: what to look for</b></summary>

- Lane arrows, crossings and building fronts stay put while the camera
  moves, so the ~200 sweeps really do line up in one world.
- Cars move on their own paths while the street stays still, because each
  object is its own layer.
- White holes = no lidar dot landed there (roofs, behind walls). Grey cars
  = only seen from behind, where there's no camera.

</details>

## What's not good yet

- Tall buildings and tree tops are thin or missing, not many lidar dots
  land up there.
- Dots no camera saw are grey. There's no rear camera.
- When the car is moving, my camera projection is 10 - 14 px off Waymo's
  (median). I don't model the cameras' rolling shutter yet, so colours
  bleed across edges.
- The sim is the simplest kind. A driven car stays on its recorded path
  and only changes speed depending on the other cars/pedestrians in front of it.

## Layout

| Path | What |
| --- | --- |
| `production/` | The project: lidar + camera → 3D point cloud, and 3D → 2D viewer. Stands alone: its own build script, tests and viewer server. See `production/README.md` |
| `experiments/gsplat/` | Gaussian splatting with gsplat as a black box (frozen). Uses production; production does not use it |
| `experiments/realplace/` | USGS aerial lidar side experiment (parked) |
| `history/` | Steps 0–7 as first written: synthetic scene, first renderer, first Waymo reader, Colab notebooks |
| `requirements.txt` | The Python env (`~/venvs/pointwalk`) |

## Quick start

Needs an NVIDIA GPU, `nvcc`, and Python with `requirements.txt` installed.
`SEG` is a Waymo Open Dataset segment name, e.g.
`11718898130355901268_2300_000_2320_000` (the city intersection).

**1. Get the data.** Download the segment's Parquet files from the Waymo
Open Dataset (needs their licence), then convert to my binary format:

```sh
mkdir -p production/data production/output production/build
python production/waymo/convert.py --input <parquet folder> --segment $SEG --out production/data/$SEG
```

**2. Build the tools.** Every build goes through one script that holds the
compiler flags:

```sh
B=production/build
for tool in split_objects borrow_colors build_ground drop_strays clean_objects mirror_objects add_ego ego_camera; do
  production/nvcc.sh production/$tool.cu -o $B/$tool
done
production/nvcc.sh production/sim/drive.cu -o $B/drive
production/nvcc.sh production/replay/viewer.cu -o $B/viewer
```

**3. Build the scene.** Takes about 2 minutes on a T4.

```sh
DATA=production/data/$SEG
OUT=production/output/$SEG

# lidar + photos -> coloured dots, split into objects and background
$B/split_objects $DATA ${OUT}_objects.bin ${OUT}_background.bin --color --all-lasers --drop-ego
# dots no camera saw borrow a colour from a neighbour within 5 cm
$B/borrow_colors --cloud ${OUT}_background.bin ${OUT}_background_borrow.bin
$B/borrow_colors --objects ${OUT}_objects.bin ${OUT}_objects_borrow.bin
# ground mesh, and the background without its ground dots
$B/build_ground ${OUT}_background_borrow.bin ${OUT}_ground.bin ${OUT}_offground.bin
$B/drop_strays ${OUT}_offground.bin ${OUT}_offground_tidy.bin
# objects: drop their road dots, mirror each vehicle's denser half, add the Waymo car
$B/clean_objects ${OUT}_objects_borrow.bin ${OUT}_ground.bin ${OUT}_objects_clean.bin
$B/mirror_objects ${OUT}_objects_clean.bin ${OUT}_objects_mirror.bin
$B/add_ego $DATA ${OUT}_objects_mirror.bin ${OUT}_objects_ego.bin
# the front camera's lens and position, for the ride view
$B/ego_camera $DATA ${OUT}_ride_camera.txt
```

**4. Run the viewer.**

```sh
python production/replay/server.py --renderer $B/viewer \
    --scene ${OUT}_offground_tidy.bin --ground ${OUT}_ground.bin --walk \
    --objects ${OUT}_objects_ego.bin --photos $DATA \
    --ride-camera ${OUT}_ride_camera.txt --sky --sim $B/drive --port 8000
```

Open `http://localhost:8000` and click the picture.

- W A S D, Q E and the arrow keys: walk and look
- Space: play / pause. `,` and `.`: one frame back / forward. `0`: start
- C: ride in the Waymo car
- On the map: tick "edit paths", drag a point on any path, tick "run sim"

**Tests** (CPU only, no GPU needed):

```sh
production/tests/run.sh
```
