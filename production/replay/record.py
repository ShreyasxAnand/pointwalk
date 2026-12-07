#!/usr/bin/env python3
"""Records one play of the clock from a running viewer server (replay/server.py), riding in the Waymo car, as three
picture series with nothing around them: the 3D view, the real front photo, the top-down map. With ffmpeg on PATH
(or the imageio-ffmpeg package) each series also becomes an .mp4.
Usage: python replay/record.py --url http://127.0.0.1:8002 --photos <converted folder> --out <folder> [--fps 10] [--boxes]"""
import argparse
import io
import json
import math
import os
import shutil
import subprocess
import sys
import urllib.request

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "waymo"))
import photofile  # noqa: E402

BOX = 9   # numbers per box in X-Boxes: type parked x z dirX dirZ halfWidth halfLength touching
TYPE_COLOR = {1: (77, 163, 255), 2: (255, 184, 77), 3: (212, 106, 212), 4: (125, 222, 106), 5: (255, 59, 59)}
PARKED_COLOR = (45, 95, 148)
PATH_COLOR = {1: (77, 163, 255, 115), 2: (255, 184, 77, 89), 4: (125, 222, 106, 115), 5: (255, 59, 59, 178)}


def get(url):
    with urllib.request.urlopen(url, timeout=60) as reply:
        return reply.read(), reply.headers


def draw_map(size, scale, ground, info, boxes_text, pose, half_fov):
    """The page's map (index.html drawMap) with every layer on, following the Waymo car: size x size pixels,
    `scale` pixels per metre, world x to the right and world z up. Drawn at twice the size, then shrunk."""
    over = 2
    w, s = size * over, scale * over
    v = [float(a) for a in boxes_text.split()]
    n = int(v[0]) if v else 0
    boxes = [v[1 + BOX * i:1 + BOX * (i + 1)] for i in range(n)]
    mid_x, mid_z = pose[0], pose[2]
    for b in boxes:
        if int(b[0]) == 5:
            mid_x, mid_z = b[2], b[3]

    def sx(x):
        return w / 2 + (x - mid_x) * s

    def sy(z):
        return w / 2 - (z - mid_z) * s

    picture = Image.new("RGB", (w, w), (0, 0, 0))
    grid = info["grid"]
    half = w / 2 / s
    if ground is not None:   # the ground picture has the largest z on top, one pixel per cell
        cell, nz = grid["cell"], grid["nz"]
        left = math.floor((mid_x - half - grid["x0"]) / cell)
        right = math.ceil((mid_x + half - grid["x0"]) / cell)
        top = math.floor(nz - (mid_z + half - grid["z0"]) / cell)
        bottom = math.ceil(nz - (mid_z - half - grid["z0"]) / cell)
        piece = ground.crop((left, top, right, bottom))
        piece = piece.resize((max(1, round((right - left) * cell * s)), max(1, round((bottom - top) * cell * s))), Image.BILINEAR)
        picture.paste(piece, (round(sx(grid["x0"] + left * cell)), round(sy(grid["z0"] + (nz - top) * cell))), piece)
    draw = ImageDraw.Draw(picture, "RGBA")
    g = math.floor((mid_x - half) / 10) * 10
    while g <= mid_x + half:
        draw.line([(sx(g), 0), (sx(g), w)], fill=(28, 28, 28), width=over)
        g += 10
    g = math.floor((mid_z - half) / 10) * 10
    while g <= mid_z + half:
        draw.line([(0, sy(g)), (w, sy(g))], fill=(28, 28, 28), width=over)
        g += 10
    for path in info["paths"]:   # every recorded path that moves, as a faint line
        xz = path["xz"]
        if path["parked"] or path["type"] == 3 or len(xz) < 4:
            continue
        points = [(sx(xz[i]), sy(xz[i + 1])) for i in range(0, len(xz), 2)]
        draw.line(points, fill=PATH_COLOR.get(path["type"], (170, 170, 170, 102)), width=round(1.5 * over), joint="curve")
    outlines = []
    for kind, parked, x, z, dx0, dz0, hw0, hl0, touching in boxes:
        length = math.hypot(dx0, dz0) or 1.0
        dx, dz = dx0 / length, dz0 / length          # length axis, world x-z
        px, pz = dz, -dx                             # width axis
        hw, hl = max(hw0, 0.15), max(hl0, 0.15)
        corners = [(sx(x + dx * a * hl + px * b * hw), sy(z + dz * a * hl + pz * b * hw))
                   for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        color = PARKED_COLOR if (int(kind) == 1 and parked == 1) else TYPE_COLOR.get(int(kind), (170, 170, 170))
        draw.polygon(corners, fill=color)
        if touching == 1:
            outlines.append(corners)
        if int(kind) in (1, 4, 5):                   # the front edge, for heading
            draw.line([corners[0], corners[1]], fill=(255, 255, 255), width=over)
    for corners in outlines:
        draw.line(corners + [corners[0]], fill=(255, 32, 32), width=round(2.5 * over))
    cam_x, cam_z, yaw = pose[0], pose[2], pose[3]    # the camera: its field of view and a dot
    reach = 30
    wedge = [(sx(cam_x), sy(cam_z))] + [(sx(cam_x + reach * math.sin(a)), sy(cam_z + reach * math.cos(a)))
                                        for a in (yaw - half_fov, yaw + half_fov)]
    draw.polygon(wedge, fill=(255, 59, 59, 64))
    r = 4 * over
    draw.ellipse([sx(cam_x) - r, sy(cam_z) - r, sx(cam_x) + r, sy(cam_z) + r], fill=(255, 59, 59))
    return picture.resize((size, size), Image.LANCZOS)


def find_ffmpeg():
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


def main():
    parser = argparse.ArgumentParser(description="Record the 3D view, the photo and the map of one play of the clock")
    parser.add_argument("--url", required=True, help="a running viewer server, e.g. http://127.0.0.1:8002")
    parser.add_argument("--photos", required=True, help="the converted folder of the same segment")
    parser.add_argument("--out", required=True, help="folder for the pictures and videos")
    parser.add_argument("--fps", type=float, default=10.0, help="pictures per second of the clock (the recording has 10)")
    parser.add_argument("--map-size", type=int, default=960, help="the map's width and height, pixels")
    parser.add_argument("--map-scale", type=float, default=8.0, help="the map's pixels per metre")
    parser.add_argument("--boxes", action="store_true", help="draw the objects' boxes over the 3D view")
    args = parser.parse_args()

    url = args.url.rstrip("/")
    info = json.loads(get(url + "/mapinfo")[0])
    ground = Image.open(io.BytesIO(get(url + "/map.png")[0])).convert("RGBA") if info["grid"].get("ground") else None
    folders = {name: os.path.join(args.out, name) for name in ("cloud", "photo", "map")}
    for folder in folders.values():
        os.makedirs(folder, exist_ok=True)

    duration, count = None, 0
    while duration is None or count / args.fps <= duration:
        clock = count / args.fps
        body, headers = get("%s/frame?f=0&r=0&u=0&t=0&l=0&c=%.3f&ride=1%s" % (url, clock, "&b=1" if args.boxes else ""))
        duration = float(headers["X-Duration"])
        pose = [float(a) for a in headers["X-Pose"].split()]
        with open(os.path.join(folders["cloud"], "%04d.jpg" % count), "wb") as f:
            f.write(body)
        draw_map(args.map_size, args.map_scale, ground, info, headers["X-Boxes"], pose,
                 float(headers["X-Half-Fov"])).save(os.path.join(folders["map"], "%04d.png" % count))
        width, height, rgb = photofile.read_photo(args.photos, int(headers["X-Clock-Frame"]), 1)
        Image.frombytes("RGB", (width, height), rgb).save(os.path.join(folders["photo"], "%04d.jpg" % count), quality=95)
        count += 1
    print(f"{count} pictures of each kind in {args.out} ({duration:.1f} s of clock at {args.fps:g} per second)")

    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        print("no ffmpeg found: pictures only, no videos")
        return 0
    for name, folder in folders.items():
        extension = "png" if name == "map" else "jpg"
        video = os.path.join(args.out, name + ".mp4")
        # H.264 needs even sizes: an odd last row or column is cut off.
        done = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", "%g" % args.fps,
                               "-i", os.path.join(folder, "%04d." + extension), "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2",
                               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", video])
        print(("wrote " if done.returncode == 0 else "FAILED: ") + video)
    return 0


if __name__ == "__main__":
    sys.exit(main())
