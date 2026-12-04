"""gsplat experiment (step 11, frozen): the step 11 commands that used to be in production/run.py.

    python experiments/gsplat/run_export.py <segment> --merge [--depth-files]
        the static coloured cloud plus its seen file (and, with --depth-files, the
        frame and cameras per dot), from this folder's merge_drive_seen
    python experiments/gsplat/run_export.py <segment> --export [--cell 0.05] [--depth] [--holdout A-B]
        start points, photos, masks and cameras for the trainer, then the export check
    python experiments/gsplat/run_export.py <segment> --pixel-check 150 --distort
        step 10's pixel check with the lens distortion applied
    any of them with --no-compensation: dots without motion compensation

Reads the converted segment from ~/data/waymo/<segment> (production's data).
Writes to ~/data/pointwalk_out/experiments/gsplat/<segment>/.
C++ programs here include production's headers (-I<repo>/production) and are
built with production's nvcc.sh into experiments/gsplat/build/. Production
never uses anything in this folder.

The trainer itself (gsplat 1.5.3, outside the repo) runs in ~/venvs/gsplat312:
    source ~/venvs/pointwalk/bin/activate && source ~/venvs/gsplat312/bin/activate
    cd ~/tools/gsplat/examples && python simple_trainer.py default \\
        --data-dir <export folder> --data-factor 1 --result-dir <run folder> \\
        --test-every 8 --disable-viewer --disable-video [--depth-loss --depth-lambda 0.1]
"""

import argparse
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PRODUCTION = os.path.join(REPO, "production")
NVCC = os.path.join(PRODUCTION, "nvcc.sh")   # production's flags, one place
DATA = os.path.expanduser("~/data/waymo")
OUTPUT = os.path.expanduser("~/data/pointwalk_out/experiments/gsplat")
BUILD = os.path.join(HERE, "build")
GSPLAT_PYTHON = os.path.expanduser("~/venvs/gsplat312/bin/python")   # numpy 1.x, OpenCV, pycolmap


def build(name):
    """Compile <name>.cu from this folder when the program is missing or older than any source."""
    source = os.path.join(HERE, name + ".cu")
    program = os.path.join(BUILD, name)
    sources = ([source, NVCC] + glob.glob(os.path.join(HERE, "*.h")) +
               glob.glob(os.path.join(PRODUCTION, "*", "*.h")) + glob.glob(os.path.join(PRODUCTION, "*", "*.cuh")))
    if os.path.exists(program) and os.path.getmtime(program) >= max(map(os.path.getmtime, sources)):
        return program
    os.makedirs(BUILD, exist_ok=True)
    cmd = [NVCC, "-I" + PRODUCTION, source, "-o", program]
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return program


def run(cmd):
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


def main():
    parser = argparse.ArgumentParser(description="gsplat experiment: trainer input from a converted Waymo segment")
    parser.add_argument("segment")
    parser.add_argument("--merge", action="store_true", help="static coloured cloud + seen file")
    parser.add_argument("--depth-files", action="store_true",
                        help="with --merge: also <cloud>_frames.bin and <cloud>_seen_cameras.bin")
    parser.add_argument("--export", action="store_true",
                        help="start points, photos, masks and cameras for the trainer, then the export check")
    parser.add_argument("--cell", type=float, default=0.15, help="with --export: start-point cell size, metres")
    parser.add_argument("--holdout", metavar="A-B",
                        help="with --export: leave frames A to B (all cameras) out of the training files")
    parser.add_argument("--depth", action="store_true",
                        help="with --export: per-photo lidar points for the trainer's depth loss "
                             "(needs --merge --depth-files first)")
    parser.add_argument("--pixel-check", type=int, metavar="F", help="step 10's pixel check, frame F")
    parser.add_argument("--distort", action="store_true", help="with --pixel-check: apply the lens distortion")
    parser.add_argument("--no-compensation", action="store_true", help="turn motion compensation off")
    args = parser.parse_args()
    if args.depth_files and not args.merge:
        sys.exit("--depth-files goes with --merge")

    folder = os.path.join(DATA, args.segment)
    if not os.path.exists(os.path.join(folder, "calibration.bin")):
        sys.exit(f"Not converted: {folder}. Run production/waymo/convert.py first.")
    out = os.path.join(OUTPUT, args.segment)
    os.makedirs(out, exist_ok=True)
    nocomp = ["--no-compensation"] if args.no_compensation else []
    cloud = os.path.join(out, f"{args.segment}_world_static_color.bin")
    base = cloud[:-len(".bin")]

    if args.pixel_check is not None:
        return run([build("check_camera_pixels_distort"), folder, str(args.pixel_check)] +
                   (["--distort"] if args.distort else []) + nocomp)

    if args.merge:
        cmd = [build("merge_drive_seen"), folder, cloud, "--static", "--color", "--seen", base + "_seen.bin"] + nocomp
        if args.depth_files:
            cmd += ["--frames", base + "_frames.bin", "--seen-cameras", base + "_seen_cameras.bin"]
        return run(cmd)

    if args.export:
        seen = base + "_seen.bin"
        if not os.path.exists(seen):
            sys.exit(f"No {seen}. Run --merge first.")
        tag = "" if args.cell == 0.15 else f"_cell{args.cell:g}"
        start = os.path.join(out, f"{args.segment}_start_points{tag}.bin")
        export = os.path.join(out, "gsplat" + tag + ("_depth" if args.depth else "") +
                              (f"_hold{args.holdout}" if args.holdout else ""))
        os.makedirs(export, exist_ok=True)
        thin = [sys.executable, os.path.join(HERE, "thin_points.py"), cloud, seen, start, "--cell", str(args.cell)]
        colmap = [GSPLAT_PYTHON, "-I", os.path.join(HERE, "export_colmap.py"), folder, start, export]
        if args.depth:
            frames, cams = base + "_frames.bin", base + "_seen_cameras.bin"
            for f in (frames, cams):
                if not os.path.exists(f):
                    sys.exit(f"No {f}. Run --merge --depth-files first.")
            tracks = os.path.join(export, "tracks.npz")
            thin += ["--frames", frames, "--seen-cameras", cams, "--tracks", tracks]
            colmap += ["--tracks", tracks]
        if args.holdout:
            colmap += ["--holdout", args.holdout]
        for cmd in [thin,
                    [build("export_cameras"), folder, start, os.path.join(export, "cameras_export.txt")],
                    colmap,
                    [GSPLAT_PYTHON, "-I", os.path.join(HERE, "check_export.py"), export, start]]:
            r = run(cmd)
            if r != 0:
                return r
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
