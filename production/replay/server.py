#!/usr/bin/env python3
"""Web server for the viewer: page moves -> one line to build/viewer (replay/viewer.cu) -> JPEG back.
Usage: python replay/server.py --renderer build/viewer --scene <cloud>.bin [--ground <ground>.bin [--walk]]
[--objects <objects>.bin [--sim build/drive]] [--sky] --port 8000
--sim: the map page can move paths and run the sim (sim/drive.cu) on them."""
import argparse
import io
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

try:
    from PIL import Image          # used to make JPEGs
except ImportError:                # without it, pictures are sent as BMP: bigger, but still work
    Image = None

HERE = os.path.dirname(os.path.abspath(__file__))

# The most the camera may move per picture, whatever the page asks for.
MAX_STEP_M = 2.0      # metres
MAX_TURN_RAD = 0.5    # radians


class Renderer:
    """Owns the drawing program and talks to it, one picture at a time."""

    def __init__(self, program, scene, extra=None):
        self.lock = threading.Lock()   # two page requests must never talk to it at once
        extra = [] if extra is None else [str(e) for e in extra]
        self.proc = subprocess.Popen([program, scene] + extra, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        hello = self.proc.stdout.readline().decode("ascii", "replace").split()
        if len(hello) not in (4, 5) or hello[0] != "POINTWALK":
            raise RuntimeError(f"the drawing program did not start properly (it said: {hello!r})")
        self.width, self.height, self.dots = int(hello[1]), int(hello[2]), int(hello[3])
        # With objects: the clock runs from 0 to this many seconds. None without objects.
        self.duration = float(hello[4]) if len(hello) == 5 else None

    def _read_exactly(self, count):
        data = self.proc.stdout.read(count)
        if data is None or len(data) != count:
            raise RuntimeError("the drawing program stopped")
        return data

    def frame(self, command):
        """Send one line, get back (7 numbers as text, raw r g b bytes, boxes text or None, frame or None)."""
        with self.lock:
            if self.proc.poll() is not None:
                raise RuntimeError("the drawing program stopped")
            self.proc.stdin.write((command + "\n").encode("ascii"))
            self.proc.stdin.flush()
            header = self.proc.stdout.readline().decode("ascii", "replace").split()
            if len(header) != 8 or header[0] != "FRAME":
                raise RuntimeError(f"unexpected reply from the drawing program: {header!r}")
            boxes = None
            clock_frame = None
            if self.duration is not None:   # with objects: "CLOCKFRAME f" and "BOXES n ..." before the bytes
                line = self.proc.stdout.readline().decode("ascii", "replace").split()
                if len(line) != 2 or line[0] != "CLOCKFRAME":
                    raise RuntimeError(f"expected a CLOCKFRAME line from the drawing program, got: {line!r}")
                clock_frame = int(line[1])
                line = self.proc.stdout.readline().decode("ascii", "replace").strip()
                if not line.startswith("BOXES"):
                    raise RuntimeError(f"expected a BOXES line from the drawing program, got: {line[:40]!r}")
                boxes = line[len("BOXES"):].strip()
            pixels = self._read_exactly(self.width * self.height * 3)
            return header[1:], pixels, boxes, clock_frame

    def map(self):
        """Ask once for the top-down map: (grid dict, nx*nz*4 RGBA bytes, list of paths)."""
        with self.lock:
            self.proc.stdin.write(b"map\n")
            self.proc.stdin.flush()
            head = self.proc.stdout.readline().decode("ascii", "replace").split()
            if len(head) != 7 or head[0] != "MAP":
                raise RuntimeError(f"unexpected reply to map: {head!r}")
            grid = {"x0": float(head[1]), "z0": float(head[2]), "cell": float(head[3]),
                    "nx": int(head[4]), "nz": int(head[5])}
            rgba = self._read_exactly(grid["nx"] * grid["nz"] * 4)
            paths = []
            for _ in range(int(head[6])):
                v = self.proc.stdout.readline().decode("ascii", "replace").split()
                paths.append({"type": int(v[0]), "parked": int(v[1]), "xz": [float(a) for a in v[3:]]})
            return grid, rgba, paths

    def paths(self, path):
        """Replace every object's path with a paths file's. False if the drawing program refused it."""
        with self.lock:
            self.proc.stdin.write(("paths " + path + "\n").encode("ascii"))
            self.proc.stdin.flush()
            reply = self.proc.stdout.readline().decode("ascii", "replace").split()
            if len(reply) != 2 or reply[0] != "PATHS":
                raise RuntimeError(f"unexpected reply to paths: {reply!r}")
            return reply[1] == "1"

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


def encode_picture(pixels, width, height, quality):
    """Raw r g b bytes -> (file bytes, content type)."""
    if Image is not None:
        out = io.BytesIO()
        Image.frombytes("RGB", (width, height), pixels).save(out, "JPEG", quality=quality)
        return out.getvalue(), "image/jpeg"
    # BMP: rows bottom to top, b g r, each row padded to 4 bytes.
    row_bytes = width * 3
    padding = b"\x00" * ((4 - row_bytes % 4) % 4)
    rows = []
    for y in range(height - 1, -1, -1):
        row = bytearray(pixels[y * row_bytes:(y + 1) * row_bytes])
        row[0::3], row[2::3] = row[2::3], row[0::3]
        rows.append(bytes(row) + padding)
    body = b"".join(rows)
    header = struct.pack("<2sIHHIIiiHHIIiiII", b"BM", 54 + len(body), 0, 0, 54,
                         40, width, height, 1, 24, 0, len(body), 2835, 2835, 0, 0)
    return header + body, "image/bmp"


def clamp(text, limit):
    """Turn a number from the page into a float no bigger than limit either way."""
    try:
        value = float(text)
    except (TypeError, ValueError):
        return 0.0
    if value != value:               # not-a-number
        return 0.0
    return max(-limit, min(limit, value))


def make_map(renderer):
    """(PNG bytes of the ground with the largest z on top, or None; the grid; the paths)."""
    grid, rgba, paths = renderer.map()
    png = None
    if grid["nx"] > 0 and grid["nz"] > 0 and Image is not None:
        picture = Image.frombytes("RGBA", (grid["nx"], grid["nz"]), rgba).transpose(Image.FLIP_TOP_BOTTOM)
        out = io.BytesIO()
        picture.save(out, "PNG")
        png = out.getvalue()
    grid["ground"] = png is not None
    return png, grid, paths


class World:
    """What the map page is told: the ground picture and the paths. With a sim program it also keeps the page's
    path edits, turns them into paths with that program, and hands those to the drawing program."""

    def __init__(self, renderer, sim=None, objects=None, ground=None):
        self.renderer = renderer
        self.sim, self.objects, self.ground = sim, objects, ground
        self.lock = threading.Lock()
        self.edits = []          # (track, entry, dx, dz, reach), in the order made
        self.sim_on = False      # True: the cars are driven and react; False: every object follows its path
        self.report = ""
        self.folder = tempfile.mkdtemp(prefix="pointwalk_paths_") if sim else None
        self.ground_png, grid, paths = make_map(renderer)
        self.grid = grid
        self.paths = paths       # as drawn now
        self.edit_paths = paths  # the recording with the edits and nobody driven: what the handles move

    def _run(self, name, extra):
        """Run the sim program into a paths file, give it to the drawing program, return (paths, what it printed)."""
        out = os.path.join(self.folder, name)
        command = [self.sim, self.objects, "-", "--paths", out] + extra
        if self.ground:
            command += ["--ground", self.ground]
        for edit in self.edits:
            command += ["--bend"] + [repr(v) for v in edit]
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError("the sim program failed: " + (done.stderr.strip() or done.stdout.strip())[-300:])
        if not self.renderer.paths(out):
            raise RuntimeError("the drawing program refused the new paths")
        return self.renderer.map()[2], done.stdout

    def apply(self):
        """Rebuild the paths from the edits, and run the sim on them if it is on."""
        self.edit_paths, _ = self._run("edited.txt", ["--no-drive"])
        self.paths, self.report = self.edit_paths, ""
        if self.sim_on:
            self.paths, self.report = self._run("driven.txt", ["--drive-ego"])

    def change(self, name, query):
        """One request from the page: edit, undo, clearedits or sim. Returns the JSON reply."""
        if not self.sim:
            raise RuntimeError("this server was started without --sim")
        with self.lock:
            before = (list(self.edits), self.sim_on)
            if name == "edit":
                self.edits.append((int(query["track"][0]), int(query["entry"][0]), clamp(query["dx"][0], 500.0),
                                   clamp(query["dz"][0], 500.0), int(query["reach"][0])))
            elif name == "undo" and self.edits:
                self.edits.pop()
            elif name == "clearedits":
                self.edits = []
            elif name == "sim":
                self.sim_on = query.get("on", ["0"])[0] == "1"
            try:
                self.apply()
            except RuntimeError:
                self.edits, self.sim_on = before
                self.apply()
                raise
            return self.json()

    def json(self):
        return json.dumps({"grid": self.grid, "paths": self.paths, "editPaths": self.edit_paths,
                           "editable": self.sim is not None, "edits": len(self.edits), "sim": self.sim_on,
                           "report": self.report}).encode("utf-8")


class Photos:
    """The recording's camera photos as JPEGs PHOTO_WIDTH wide, read with waymo/photofile.py. A background
    thread makes all of them at start (front camera first); a photo asked for before then is made on the spot."""

    PHOTO_WIDTH = 640

    def __init__(self, folder, quality):
        sys.path.insert(0, os.path.join(HERE, "..", "waymo"))
        import photofile
        self.photofile = photofile
        self.folder = folder
        self.quality = quality
        self.lock = threading.Lock()
        self.cache = {}   # (frame, camera) -> JPEG bytes
        keys = sorted(photofile.photos_in(folder), key=lambda k: (k[1], k[0]))   # camera 1 (front) first
        threading.Thread(target=self._prepare, args=(keys,), daemon=True).start()

    def _make(self, frame, camera):
        width, height, rgb = self.photofile.read_photo(self.folder, frame, camera)
        picture = Image.frombytes("RGB", (width, height), rgb)
        picture = picture.resize((self.PHOTO_WIDTH, round(self.PHOTO_WIDTH * height / width)), Image.BILINEAR)
        out = io.BytesIO()
        picture.save(out, "JPEG", quality=self.quality)
        return out.getvalue()

    def _prepare(self, keys):
        made = 0
        for key in keys:
            with self.lock:
                if key in self.cache:
                    continue
            try:
                body = self._make(*key)
            except (OSError, ValueError):
                continue                     # a frame that was not converted
            with self.lock:
                self.cache[key] = body
            made += 1
        print(f"viewer server: {made} photos ready", flush=True)

    def jpeg(self, frame, camera):
        with self.lock:
            body = self.cache.get((frame, camera))
        if body is None:
            body = self._make(frame, camera)
            with self.lock:
                self.cache[(frame, camera)] = body
        return body


def half_fov(ride_camera):
    """Half the lens's horizontal angle, radians: from a ride camera file's first line, else the viewer's default lens."""
    width, fx = 640.0, 500.0
    if ride_camera:
        with open(ride_camera) as f:
            first = f.readline().split()
        if len(first) == 7 and first[0] == "PWRIDECAM1":
            width, fx = float(first[1]), float(first[3])
    return math.atan(width / 2 / fx)


def make_handler(renderer, quality, world, photos=None, fov=None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):    # stay quiet: one line per picture would flood the log
            pass

        def send_bytes(self, status, content_type, body, extra=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for name, value in (extra or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            name = url.path.rstrip("/").split("/")[-1]   # works under any prefix a proxy adds
            query = parse_qs(url.query)

            def number(key, limit):
                return clamp(query.get(key, ["0"])[0], limit)

            try:
                if name in ("", "index.html"):
                    with open(os.path.join(HERE, "index.html"), "rb") as f:
                        self.send_bytes(200, "text/html; charset=utf-8", f.read())
                elif name == "map.png" and world.ground_png is not None:
                    self.send_bytes(200, "image/png", world.ground_png)
                elif name == "photo" and photos is not None:
                    try:
                        frame = int(query.get("frame", ["-1"])[0])
                        camera = int(query.get("cam", ["1"])[0])
                    except ValueError:
                        frame, camera = -1, 0
                    if frame < 0 or camera not in photos.photofile.CAMERA_NAMES:
                        self.send_bytes(404, "text/plain", b"no such photo")
                    else:
                        try:
                            self.send_bytes(200, "image/jpeg", photos.jpeg(frame, camera))
                        except (OSError, ValueError) as problem:
                            self.send_bytes(404, "text/plain", str(problem).encode("utf-8"))
                elif name == "mapinfo":
                    self.send_bytes(200, "application/json", world.json())
                elif name in ("edit", "undo", "clearedits", "sim"):
                    try:
                        self.send_bytes(200, "application/json", world.change(name, query))
                    except (KeyError, ValueError):
                        self.send_bytes(400, "text/plain", b"bad edit")
                elif name == "ping":
                    self.send_bytes(200, "text/plain", b"ok")
                elif name == "frame":
                    if query.get("reset", ["0"])[0] == "1":
                        command = "reset"
                    else:
                        command = "%f %f %f %f %f" % (
                            number("f", MAX_STEP_M), number("r", MAX_STEP_M), number("u", MAX_STEP_M),
                            number("t", MAX_TURN_RAD), number("l", MAX_TURN_RAD))
                        if renderer.duration is not None and "c" in query:   # the clock, seconds
                            clock = min(max(clamp(query["c"][0], renderer.duration), 0.0), renderer.duration)
                            command += " %f" % clock
                            command += " %d" % (1 if query.get("ride", ["0"])[0] == "1" else 0)
                            command += " %d" % (1 if query.get("b", ["0"])[0] == "1" else 0)   # boxes over the picture
                    info, pixels, boxes, clock_frame = renderer.frame(command)
                    body, content_type = encode_picture(pixels, renderer.width, renderer.height, quality)
                    headers = {
                        "X-Pose": " ".join(info[0:5]),       # x y z yaw pitch
                        "X-Kernel-Ms": info[5],
                        "X-Frame-Ms": info[6],
                        "X-Dots": str(renderer.dots),
                        "X-Half-Fov": "%f" % fov,
                    }
                    if renderer.duration is not None:
                        headers["X-Duration"] = "%f" % renderer.duration
                        headers["X-Boxes"] = boxes   # for the top-down map
                        headers["X-Clock-Frame"] = str(clock_frame)
                    self.send_bytes(200, content_type, body, headers)
                else:
                    self.send_bytes(404, "text/plain", b"not found")
            except RuntimeError as problem:
                self.send_bytes(503, "text/plain", str(problem).encode("utf-8"))
            except (BrokenPipeError, ConnectionResetError):
                pass                                        # the page went away mid-reply

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Web server for the pointwalk viewer")
    parser.add_argument("--renderer", required=True, help="path to the drawing program (production/build/viewer)")
    parser.add_argument("--scene", required=True, help="a point-cloud file (PWSCENE1), e.g. production/output/<segment>/<cloud>.bin")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--quality", type=int, default=80, help="JPEG quality, 1 to 95")
    parser.add_argument("--extra", help="one extra argument passed to the drawing program, after the scene")
    parser.add_argument("--ground", help="a ground file from build_ground: draw the solid ground too")
    parser.add_argument("--walk", action="store_true", help="with --ground: the camera stays at eye height above the ground")
    parser.add_argument("--sky", action="store_true", help="paint the pixels no dot lands on as sky")
    parser.add_argument("--objects", help="an objects file from split_objects or clean_objects: draw the objects, with a clock")
    parser.add_argument("--ride-camera", help="with --objects: a file from ego_camera: its lens for every picture; riding sits at it")
    parser.add_argument("--mark", type=int, help="with --objects: the track whose box is red in the 3D view")
    parser.add_argument("--sim", help="with --objects: the sim program (production/build/drive): the map page can move paths and run it")
    parser.add_argument("--photos", help="with --objects: the converted folder whose camera photos the page shows on the clock")
    args = parser.parse_args()
    if args.walk and not args.ground:
        parser.error("--walk needs --ground")
    if args.photos and not args.objects:
        parser.error("--photos needs --objects (the clock picks the photo)")
    if args.sim and not args.objects:
        parser.error("--sim needs --objects")
    if args.photos and Image is None:
        parser.error("--photos needs Pillow")

    extra = [] if args.extra is None else [args.extra]
    if args.ground:
        extra += ["--ground", args.ground]
    if args.walk:
        extra.append("--walk")
    if args.objects:
        extra += ["--objects", args.objects]
    if args.sky:
        extra.append("--sky")
    if args.ride_camera:
        extra += ["--ride-camera", args.ride_camera]
    if args.mark is not None:
        extra += ["--mark", str(args.mark)]
    renderer = Renderer(args.renderer, args.scene, extra)
    world = World(renderer, args.sim, args.objects, args.ground)
    photos = Photos(args.photos, args.quality) if args.photos else None
    server = ThreadingHTTPServer((args.host, args.port), make_handler(renderer, args.quality, world, photos,
                                                                     half_fov(args.ride_camera)))
    server.daemon_threads = True
    print(f"viewer server: {renderer.dots} dots, {renderer.width}x{renderer.height}, "
          f"http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        renderer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
