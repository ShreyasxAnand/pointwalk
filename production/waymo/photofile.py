"""Reads one converted photo file (camera/frameFFFF_cameraC.bin, PWPHOTO1), as waymofile.h readWaymoPhoto does.
Camera names: 1 front, 2 front-left, 3 front-right, 4 left, 5 right."""
import os
import re
import struct

HEADER_BYTES = 8 + 8 + 5 * 4 + 16 * 8 + 4 * 8   # 196
CAMERA_NAMES = {1: "front", 2: "front-left", 3: "front-right", 4: "left", 5: "right"}


def photo_path(folder, frame, camera):
    return os.path.join(folder, "camera", "frame%04d_camera%d.bin" % (frame, camera))


def photos_in(folder):
    """Every (frame, camera) with a photo file in folder/camera."""
    found = []
    for name in os.listdir(os.path.join(folder, "camera")):
        m = re.fullmatch(r"frame(\d{4})_camera(\d)\.bin", name)
        if m:
            found.append((int(m.group(1)), int(m.group(2))))
    return found


def read_photo(folder, frame, camera):
    """(width, height, RGB bytes with row 0 at the top). Raises ValueError for a file that is not a photo."""
    path = photo_path(folder, frame, camera)
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < HEADER_BYTES or data[:8] != b"PWPHOTO1":
        raise ValueError(f"{path}: not a photo file")
    _timestamp, _frame, _camera, width, height, channels = struct.unpack_from("<qiiiii", data, 8)
    if channels != 3 or width <= 0 or height <= 0 or len(data) != HEADER_BYTES + width * height * 3:
        raise ValueError(f"{path}: {width} x {height} x {channels} does not match the file's {len(data)} bytes")
    return width, height, data[HEADER_BYTES:]
