"""Build a point cloud from converted Waymo data.

    python production/run.py                                  list the segments in data/
    python production/run.py <segment>                        frame 0, top laser
    python production/run.py <segment> --frame 5 --laser 1
    python production/run.py <segment> --merge                every frame, world frame
    python production/run.py <segment> --merge --hold 50      every frame but 50
    python production/run.py <segment> --check 20 --against 21   step 8 check: frame 20
                                                              vs frame 21, both by their poses
    python production/run.py <segment> --merge --static       step 9: without moving objects
    python production/run.py <segment> --check 20 --against 21 --static
    python production/run.py <segment> --count-check          step 9: dots in Waymo's boxes
    python production/run.py <segment> --merge --static --color   step 10: colours from the photos
    python production/run.py <segment> --merge --static --color --seen   step 11: also the seen file
    python production/run.py <segment> --export               step 11: trainer input + export check
    any of the above with --no-compensation: dots without motion compensation (as before 2026-11-29)
    python production/run.py <segment> --export --cell 0.05 [--depth]   run 1b / 1c inputs
    python production/run.py <segment> --pixel-check 150      step 10: our pixel vs Waymo's
    python production/run.py <segment> --pixel-check 150 --distort   step 11: same, through the lens distortion

data/<segment>/ must already hold step 1's output (production/waymo/convert.py).
This never downloads anything. The point cloud goes to
output/<segment>/frameFFFF_laserL_vehicle.bin, a point-cloud file (pointcloud.h),
in the vehicle frame. --merge writes output/<segment>/<segment>_world.bin
(or <segment>_world_hold0050.bin with --hold 50), the top laser's frames in
the world frame, origin at frame 0's vehicle position. --static drops the dots
inside the boxes of objects that move (output: <segment>_world_static.bin).
--color colours the dots from the camera photos (_color added to the name).

To look at a result, from the repo root (VS Code forwards the port; open
http://localhost:8000 on the Mac):
    tools/nvcc.sh src/viewer.cu -o build/viewer
    python viewer/server.py --renderer build/viewer --scene <file> --port 8000

Compiles the program into production/build/ first (tools/nvcc.sh holds
the flags), but only when a source file is newer than the program.
"""

import argparse
import glob
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUTPUT = os.path.join(HERE, "output")
BUILD = os.path.join(HERE, "build")
NVCC = os.path.join(os.path.dirname(HERE), "tools", "nvcc.sh")   # every nvcc flag lives there
GSPLAT_PYTHON = os.path.expanduser("~/venvs/gsplat312/bin/python")   # step 11: numpy 1.x, OpenCV, pycolmap


def frames_of(segment):
    """{laser: sorted frame numbers} that have a range image in data/<segment>/range/."""
    found = {}
    for path in glob.glob(os.path.join(DATA, segment, "range", "frame*_laser*.bin")):
        m = re.match(r"frame(\d+)_laser(\d+)\.bin$", os.path.basename(path))
        if m:
            found.setdefault(int(m.group(2)), []).append(int(m.group(1)))
    return {laser: sorted(frames) for laser, frames in found.items()}


def list_segments():
    segments = sorted(d for d in os.listdir(DATA)
                      if os.path.exists(os.path.join(DATA, d, "calibration.bin")))
    if not segments:
        print(f"No converted segments in {DATA}. Run production/waymo/convert.py first.")
        return
    for segment in segments:
        frames = frames_of(segment).get(1, [])
        span = f"frames {frames[0]} to {frames[-1]} ({len(frames)})" if frames else "no frames"
        print(f"{segment}   laser 1: {span}")


def build(name):
    """Compile production/<name>.cu if the program is missing or older than any production source
    or the flags. Returns the program's path."""
    source = os.path.join(HERE, name + ".cu")
    program = os.path.join(BUILD, name)
    sources = [source, NVCC] + glob.glob(os.path.join(HERE, "*", "*.h")) + glob.glob(os.path.join(HERE, "*", "*.cuh"))
    if os.path.exists(program) and os.path.getmtime(program) >= max(map(os.path.getmtime, sources)):
        return program
    os.makedirs(BUILD, exist_ok=True)
    cmd = [NVCC, source, "-o", program]
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return program


def main():
    parser = argparse.ArgumentParser(description="Converted Waymo data -> point cloud")
    parser.add_argument("segment", nargs="?", help="a folder name in production/data/; leave out to list them")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--laser", type=int, default=1)
    parser.add_argument("--merge", action="store_true", help="merge every converted frame of the top laser, world frame")
    parser.add_argument("--hold", type=int, help="with --merge: leave this frame out")
    parser.add_argument("--check", type=int, metavar="F",
                        help="step 8 check: frame F's ranges against frame K's dots, both placed by their poses")
    parser.add_argument("--against", type=int, metavar="K", help="with --check: the other frame")
    parser.add_argument("--static", action="store_true",
                        help="with --merge or --check: drop the dots inside moving objects' boxes")
    parser.add_argument("--color", action="store_true", help="with --merge: colour the dots from the camera photos")
    parser.add_argument("--seen", action="store_true",
                        help="with --merge --color: also write <cloud>_seen.bin, 1 byte per dot (step 11)")
    parser.add_argument("--depth-files", action="store_true",
                        help="with --seen: also <cloud>_frames.bin and <cloud>_seen_cameras.bin (step 11)")
    parser.add_argument("--pixel-check", type=int, metavar="F",
                        help="step 10 check: frame F, our pixel for each dot vs Waymo's")
    parser.add_argument("--distort", action="store_true",
                        help="with --pixel-check: apply the lens distortion to our pixel (step 11)")
    parser.add_argument("--export", action="store_true",
                        help="step 11: start points, photos, masks and cameras for the trainer "
                             "(output/<segment>/gsplat/), then the export check; needs the --seen cloud")
    parser.add_argument("--cell", type=float, default=0.15,
                        help="with --export: start-point cell size, metres (default 0.15)")
    parser.add_argument("--holdout", metavar="A-B",
                        help="with --export: leave frames A to B (all cameras) out of the training files")
    parser.add_argument("--depth", action="store_true",
                        help="with --export: per-photo lidar points for the trainer's depth loss "
                             "(needs merge_drive's --frames and --seen-cameras files)")
    parser.add_argument("--no-compensation", action="store_true",
                        help="turn motion compensation off (per-dot lidar_pose, photo poses); on by default")
    parser.add_argument("--count-check", action="store_true",
                        help="step 9 check: our dots in each Waymo box vs Waymo's count")
    args = parser.parse_args()
    if args.hold is not None and not args.merge:
        sys.exit("--hold goes with --merge")
    if args.static and not (args.merge or args.check is not None):
        sys.exit("--static goes with --merge or --check")
    if args.color and not args.merge:
        sys.exit("--color goes with --merge")
    if args.seen and not args.color:
        sys.exit("--seen goes with --merge --color")
    if args.depth_files and not args.seen:
        sys.exit("--depth-files goes with --seen")
    if args.distort and args.pixel_check is None:
        sys.exit("--distort goes with --pixel-check")

    if args.segment is None:
        list_segments()
        return 0

    folder = os.path.join(DATA, args.segment)
    if not os.path.exists(os.path.join(folder, "calibration.bin")):
        sys.exit(f"Not converted: {folder}. Run production/waymo/convert.py first.")
    os.makedirs(os.path.join(OUTPUT, args.segment), exist_ok=True)

    if (args.check is None) != (args.against is None):
        sys.exit("--check and --against go together")
    nocomp = ["--no-compensation"] if args.no_compensation else []
    if args.pixel_check is not None:
        cmd = ([build("check_camera_pixels"), folder, str(args.pixel_check)] + (["--distort"] if args.distort else []) +
               nocomp)
        print("$ " + " ".join(cmd), flush=True)
        return subprocess.run(cmd).returncode

    if args.export:
        out = os.path.join(OUTPUT, args.segment)
        cloud = os.path.join(out, f"{args.segment}_world_static_color.bin")
        seen = cloud[:-len(".bin")] + "_seen.bin"
        if not os.path.exists(seen):
            sys.exit(f"No {seen}. Run --merge --static --color --seen first.")
        tag = "" if args.cell == 0.15 else f"_cell{args.cell:g}"
        start = os.path.join(out, f"{args.segment}_start_points{tag}.bin")
        export = os.path.join(out, "gsplat" + tag + ("_depth" if args.depth else "") +
                              (f"_hold{args.holdout}" if args.holdout else ""))
        os.makedirs(export, exist_ok=True)
        thin = [sys.executable, os.path.join(HERE, "gsplat", "thin_points.py"), cloud, seen, start,
                "--cell", str(args.cell)]
        colmap = [GSPLAT_PYTHON, "-I", os.path.join(HERE, "gsplat", "export_colmap.py"), folder, start, export]
        if args.depth:
            base = cloud[:-len(".bin")]
            frames, cams = base + "_frames.bin", base + "_seen_cameras.bin"
            for f in (frames, cams):
                if not os.path.exists(f):
                    sys.exit(f"No {f}. Run --merge --static --color --seen --depth-files first.")
            tracks = os.path.join(export, "tracks.npz")
            thin += ["--frames", frames, "--seen-cameras", cams, "--tracks", tracks]
            colmap += ["--tracks", tracks]
        if args.holdout:
            colmap += ["--holdout", args.holdout]
        steps = [
            thin,
            [build("export_cameras"), folder, start, os.path.join(export, "cameras_export.txt")],
            colmap,
            [GSPLAT_PYTHON, "-I", os.path.join(HERE, "gsplat", "check_export.py"), export, start],
        ]
        for cmd in steps:
            print("$ " + " ".join(cmd), flush=True)
            r = subprocess.run(cmd).returncode
            if r != 0:
                return r
        return 0

    if args.count_check:
        cmd = [build("check_points_in_boxes"), folder] + nocomp
        print("$ " + " ".join(cmd), flush=True)
        return subprocess.run(cmd).returncode

    static = ["--static"] if args.static else []
    if args.check is not None:
        cmd = [build("check_held_out"), folder, str(args.check), str(args.against)] + static + nocomp
        print("$ " + " ".join(cmd), flush=True)
        return subprocess.run(cmd).returncode

    if args.merge:
        program = build("merge_drive")
        name = (f"{args.segment}_world" + ("_static" if args.static else "") + ("_color" if args.color else "") +
                ("" if args.hold is None else f"_hold{args.hold:04d}") + ".bin")
        out = os.path.join(OUTPUT, args.segment, name)
        cmd = ([program, folder, out] + ([] if args.hold is None else [str(args.hold)]) + static +
               (["--color"] if args.color else []) + nocomp + (["--seen", out[:-len(".bin")] + "_seen.bin"] if args.seen else []) +
               (["--frames", out[:-len(".bin")] + "_frames.bin",
                 "--seen-cameras", out[:-len(".bin")] + "_seen_cameras.bin"] if args.depth_files else []))
        print("$ " + " ".join(cmd), flush=True)
        return subprocess.run(cmd).returncode

    if args.frame not in frames_of(args.segment).get(args.laser, []):
        sys.exit(f"No range image for frame {args.frame}, laser {args.laser} in {folder}/range/")

    program = build("waymo_to_points")
    out = os.path.join(OUTPUT, args.segment, f"frame{args.frame:04d}_laser{args.laser}_vehicle.bin")
    cmd = [program, folder, str(args.frame), str(args.laser), out] + nocomp
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    sys.exit(main())
