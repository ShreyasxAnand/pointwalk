"""Build point clouds and run the checks from converted Waymo data (data/<segment>/ -> output/<segment>/).
Compiles production/<name>.cu into build/ with nvcc.sh when a source is newer; -h lists the options."""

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
NVCC = os.path.join(HERE, "nvcc.sh")   # every nvcc flag lives there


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
    """Compile production/<name>.cu if missing or older than any source or nvcc.sh; return its path."""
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
    parser.add_argument("--merge", action="store_true", help="merge every converted frame (top laser; see --all-lasers), world frame")
    parser.add_argument("--hold", type=int, help="with --merge: leave this frame out")
    parser.add_argument("--check", type=int, metavar="F",
                        help="held-out check: frame F's ranges against frame K's dots, both placed by their poses")
    parser.add_argument("--against", type=int, metavar="K", help="with --check: the other frame")
    parser.add_argument("--static", action="store_true",
                        help="with --merge or --check: drop the dots inside moving objects' boxes")
    parser.add_argument("--color", action="store_true", help="with --merge: colour the dots from the camera photos")
    parser.add_argument("--all-lasers", action="store_true", help="with --merge: lasers 1-5, not only the top laser")
    parser.add_argument("--drop-ego", action="store_true", help="with --merge: drop dots inside our own vehicle's box")
    parser.add_argument("--pixel-check", type=int, metavar="F",
                        help="pixel check: frame F, our pixel for each dot vs Waymo's")
    parser.add_argument("--no-compensation", action="store_true",
                        help="turn motion compensation off (per-dot lidar_pose, photo poses); on by default")
    parser.add_argument("--count-check", action="store_true",
                        help="box count check: our dots in each Waymo box vs Waymo's count")
    args = parser.parse_args()
    if args.hold is not None and not args.merge:
        sys.exit("--hold goes with --merge")
    if args.static and not (args.merge or args.check is not None):
        sys.exit("--static goes with --merge or --check")
    if args.color and not args.merge:
        sys.exit("--color goes with --merge")
    if args.all_lasers and not args.merge:
        sys.exit("--all-lasers goes with --merge")
    if args.drop_ego and not args.merge:
        sys.exit("--drop-ego goes with --merge")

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
        cmd = [build("check_camera_pixels"), folder, str(args.pixel_check)] + nocomp
        print("$ " + " ".join(cmd), flush=True)
        return subprocess.run(cmd).returncode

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
                ("_all" if args.all_lasers else "") + ("_noego" if args.drop_ego else "") +
                ("" if args.hold is None else f"_hold{args.hold:04d}") + ".bin")
        out = os.path.join(OUTPUT, args.segment, name)
        cmd = ([program, folder, out] + ([] if args.hold is None else [str(args.hold)]) + static +
               (["--color"] if args.color else []) + (["--all-lasers"] if args.all_lasers else []) +
               (["--drop-ego"] if args.drop_ego else []) + nocomp)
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
