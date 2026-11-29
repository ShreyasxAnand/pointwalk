"""Convert one Waymo Open Dataset v2 segment from Parquet to plain binary files.

    python convert.py --input <folder> --segment <id> --out <dir>
    python convert.py --input <folder> --segment <id> --out <dir> --frames 3

<folder> holds lidar/, lidar_calibration/, lidar_pose/, lidar_box/,
camera_image/, camera_calibration/, lidar_camera_projection/ and
vehicle_pose/. It can be a local folder, gs://... or s3://...

What gets written (the byte layout is in DATA_FORMAT.md):

    <out>/calibration.bin                    every laser: extrinsic, beam inclinations
    <out>/poses.bin                          every frame: timestamp, vehicle pose
    <out>/boxes.bin                          every labelled object box of every frame
    <out>/camera_calibration.bin             every camera: intrinsics, extrinsic, size
    <out>/range/frame0000_laser1.bin         one range image: first return, all channels
    <out>/range/frame0000_laser2.bin         ...
    <out>/range/frame0000_laser1_pose.bin    one per-box pose image (top laser only)
    <out>/range/frame0000_laser1_campix.bin  Waymo's pixel per range-image box (top laser only)
    <out>/camera/frame0000_camera1.bin       one photo, decoded to RGB, with its pose and times

No number is changed on the way: same order, same axes, same units as Waymo
stores them. This file does no geometry. The one exception: photos are
decoded from JPEG (PIL) to plain RGB; the pixels are PIL's decoding.

--frames N writes range images, per-box poses, Waymo's pixels and photos for
the first N frames only (frame numbers 0 to N - 1). calibration.bin,
poses.bin, boxes.bin and camera_calibration.bin are small and are always
written whole.
"""

import argparse
import io
import os
import struct

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

import wod_tables as wod


def write_calibration(fs, root, segment, out_dir):
    """Write calibration.bin. Returns the laser names, smallest first."""
    path = wod.require_table(fs, root, "lidar_calibration", segment)
    columns = [wod.KEY_LASER, wod.CALIB_EXTRINSIC, wod.CALIB_BEAM_MIN,
               wod.CALIB_BEAM_MAX, wod.CALIB_BEAM_VALUES]
    table = pd.read_parquet(path, columns=columns, filesystem=fs)
    table = table.sort_values(wod.KEY_LASER)

    with open(os.path.join(out_dir, "calibration.bin"), "wb") as f:
        f.write(struct.pack("<8si", b"PWCALIB1", len(table)))
        for _, row in table.iterrows():
            extrinsic = np.asarray(row[wod.CALIB_EXTRINSIC], dtype="<f8")
            if extrinsic.size != 16:
                raise SystemExit(f"laser {row[wod.KEY_LASER]}: extrinsic has {extrinsic.size} numbers, expected 16")
            # Only some lasers carry a table of beam angles. The others have null
            # here and give just a smallest and a largest angle.
            values = row[wod.CALIB_BEAM_VALUES]
            beams = np.zeros(0, dtype="<f8") if values is None else np.asarray(values, dtype="<f8")
            f.write(struct.pack("<ii", int(row[wod.KEY_LASER]), beams.size))
            f.write(extrinsic.tobytes())
            f.write(struct.pack("<dd", row[wod.CALIB_BEAM_MIN], row[wod.CALIB_BEAM_MAX]))
            f.write(beams.tobytes())
    return [int(x) for x in table[wod.KEY_LASER]]


def write_poses(fs, root, segment, out_dir):
    """Write poses.bin. Returns {timestamp: frame number}, frames in time order."""
    path = wod.require_table(fs, root, "vehicle_pose", segment)
    table = pd.read_parquet(path, columns=[wod.KEY_TIMESTAMP, wod.POSE_TRANSFORM], filesystem=fs)
    table = table.sort_values(wod.KEY_TIMESTAMP)
    if table[wod.KEY_TIMESTAMP].duplicated().any():
        raise SystemExit("vehicle_pose has two rows with the same timestamp")

    frame_of = {}
    with open(os.path.join(out_dir, "poses.bin"), "wb") as f:
        f.write(struct.pack("<8si", b"PWPOSES1", len(table)))
        for frame, (_, row) in enumerate(table.iterrows()):
            timestamp = int(row[wod.KEY_TIMESTAMP])
            transform = np.asarray(row[wod.POSE_TRANSFORM], dtype="<f8")
            if transform.size != 16:
                raise SystemExit(f"frame {frame}: pose has {transform.size} numbers, expected 16")
            f.write(struct.pack("<q", timestamp))
            f.write(transform.tobytes())
            frame_of[timestamp] = frame
    return frame_of


def write_boxes(fs, root, segment, out_dir, frame_of):
    """Write boxes.bin: every row of lidar_box, sorted by frame, then object id. Returns the row count."""
    path = wod.require_table(fs, root, "lidar_box", segment)
    columns = ([wod.KEY_TIMESTAMP, wod.KEY_OBJECT] + wod.BOX_CENTER + wod.BOX_SIZE +
               [wod.BOX_HEADING, wod.BOX_TYPE, wod.BOX_NUM_POINTS, wod.BOX_NUM_TOP_POINTS])
    table = pd.read_parquet(path, columns=columns, filesystem=fs)
    unknown = set(int(t) for t in table[wod.KEY_TIMESTAMP]) - set(frame_of)
    if unknown:
        raise SystemExit(f"lidar_box has {len(unknown)} timestamps with no row in vehicle_pose, first {min(unknown)}")
    table = table.assign(frame=[frame_of[int(t)] for t in table[wod.KEY_TIMESTAMP]])
    table = table.sort_values(["frame", wod.KEY_OBJECT])
    if table.duplicated(["frame", wod.KEY_OBJECT]).any():
        raise SystemExit("lidar_box has one object twice in the same frame")

    with open(os.path.join(out_dir, "boxes.bin"), "wb") as f:
        f.write(struct.pack("<8si", b"PWBOXES1", len(table)))
        for _, row in table.iterrows():
            object_id = row[wod.KEY_OBJECT].encode("ascii")
            f.write(struct.pack("<qiii", int(row[wod.KEY_TIMESTAMP]), int(row["frame"]),
                                int(row[wod.BOX_TYPE]), len(object_id)))
            f.write(object_id)
            f.write(struct.pack("<7d", *(float(row[c]) for c in wod.BOX_CENTER + wod.BOX_SIZE + [wod.BOX_HEADING])))
            f.write(struct.pack("<qq", int(row[wod.BOX_NUM_POINTS]), int(row[wod.BOX_NUM_TOP_POINTS])))
    return len(table)


def write_camera_calibration(fs, root, segment, out_dir):
    """Write camera_calibration.bin. Returns {camera: (width, height)}."""
    path = wod.require_table(fs, root, "camera_calibration", segment)
    columns = ([wod.KEY_CAMERA, wod.CAMCAL_WIDTH, wod.CAMCAL_HEIGHT, wod.CAMCAL_SHUTTER_DIRECTION,
                wod.CAMCAL_EXTRINSIC] + wod.CAMCAL_INTRINSIC)
    table = pd.read_parquet(path, columns=columns, filesystem=fs).sort_values(wod.KEY_CAMERA)
    sizes = {}
    with open(os.path.join(out_dir, "camera_calibration.bin"), "wb") as f:
        f.write(struct.pack("<8si", b"PWCAMCA1", len(table)))
        for _, row in table.iterrows():
            extrinsic = np.asarray(row[wod.CAMCAL_EXTRINSIC], dtype="<f8")
            if extrinsic.size != 16:
                raise SystemExit(f"camera {row[wod.KEY_CAMERA]}: extrinsic has {extrinsic.size} numbers, expected 16")
            camera, width, height = int(row[wod.KEY_CAMERA]), int(row[wod.CAMCAL_WIDTH]), int(row[wod.CAMCAL_HEIGHT])
            f.write(struct.pack("<iiii", camera, width, height, int(row[wod.CAMCAL_SHUTTER_DIRECTION])))
            f.write(struct.pack("<9d", *(float(row[c]) for c in wod.CAMCAL_INTRINSIC)))
            f.write(extrinsic.tobytes())
            sizes[camera] = (width, height)
    return sizes


def write_photos(fs, root, segment, out_dir, frame_of, sizes, max_frames=None):
    """Write one decoded photo per (frame, camera). Returns the pairs written and the byte total.

    One row (one JPEG) is in memory at a time. A photo must decode to RGB at
    the size its calibration gives.
    """
    path = wod.require_table(fs, root, "camera_image", segment)
    photo_dir = os.path.join(out_dir, "camera")
    os.makedirs(photo_dir, exist_ok=True)
    columns = [wod.KEY_TIMESTAMP, wod.KEY_CAMERA, wod.CAMERA_IMAGE, wod.CAMERA_POSE] + wod.CAMERA_TIMES
    written = set()
    total_bytes = 0
    num_frames = len(frame_of) if max_frames is None else min(max_frames, len(frame_of))
    wanted = num_frames * len(sizes)
    with fs.open(path, "rb") as source:
        parquet = pq.ParquetFile(source)
        for batch in parquet.iter_batches(batch_size=1, columns=columns):
            row = {name: batch.column(name)[0].as_py() for name in columns}
            timestamp, camera = row[wod.KEY_TIMESTAMP], row[wod.KEY_CAMERA]
            if timestamp not in frame_of:
                raise SystemExit(f"camera_image row at timestamp {timestamp} has no row in vehicle_pose")
            frame = frame_of[timestamp]
            if frame >= num_frames:
                continue   # past the --frames limit
            if camera not in sizes:
                raise SystemExit(f"frame {frame}: camera {camera} has a photo but no calibration")
            if (frame, camera) in written:
                raise SystemExit(f"frame {frame} camera {camera} appears twice in the camera_image table")
            image = Image.open(io.BytesIO(row[wod.CAMERA_IMAGE]))
            if image.mode != "RGB" or image.size != sizes[camera]:
                raise SystemExit(f"frame {frame} camera {camera}: photo is {image.mode} {image.size}, "
                                 f"expected RGB {sizes[camera]}")
            pixels = np.asarray(image, dtype=np.uint8)   # height x width x 3, row 0 at the top
            pose = np.asarray(row[wod.CAMERA_POSE], dtype="<f8")
            if pose.size != 16:
                raise SystemExit(f"frame {frame} camera {camera}: pose has {pose.size} numbers, expected 16")
            width, height = image.size
            name = f"frame{frame:04d}_camera{camera}.bin"
            with open(os.path.join(photo_dir, name), "wb") as f:
                f.write(struct.pack("<8sqiiiii", b"PWPHOTO1", timestamp, frame, camera, width, height, 3))
                f.write(pose.tobytes())
                f.write(struct.pack("<4d", *(float(row[c]) for c in wod.CAMERA_TIMES)))
                f.write(pixels.tobytes())
            written.add((frame, camera))
            total_bytes += 196 + pixels.nbytes
            if camera == min(sizes) and frame % 20 == 0:
                print(f"  photos: frame {frame} of {num_frames}", flush=True)
            if max_frames is not None and len(written) >= wanted:
                break   # everything asked for is written
    return written, total_bytes


def write_camera_pixels(fs, root, segment, out_dir, frame_of, max_frames=None, laser=1):
    """Write Waymo's pixel per range-image box, one file per frame, top laser only.

    Returns the frames written and the byte total. Same reading and stopping as write_lidar_poses.
    """
    path = wod.require_table(fs, root, "lidar_camera_projection", segment)
    range_dir = os.path.join(out_dir, "range")
    os.makedirs(range_dir, exist_ok=True)
    columns = [wod.KEY_TIMESTAMP, wod.KEY_LASER, wod.CAMPROJ_VALUES, wod.CAMPROJ_SHAPE]
    written = set()
    total_bytes = 0
    num_frames = len(frame_of) if max_frames is None else min(max_frames, len(frame_of))
    with fs.open(path, "rb") as source:
        parquet = pq.ParquetFile(source)
        for batch in parquet.iter_batches(batch_size=1, columns=columns):
            if batch.column(wod.KEY_LASER)[0].as_py() != laser:
                continue
            timestamp = batch.column(wod.KEY_TIMESTAMP)[0].as_py()
            if timestamp not in frame_of:
                raise SystemExit(f"lidar_camera_projection row at timestamp {timestamp} has no row in vehicle_pose")
            frame = frame_of[timestamp]
            if frame >= num_frames:
                continue
            H, W, C = batch.column(wod.CAMPROJ_SHAPE)[0].as_py()
            values = batch.column(wod.CAMPROJ_VALUES).flatten().to_numpy(zero_copy_only=False)
            if C != 6 or values.size != H * W * C:
                raise SystemExit(f"frame {frame} laser {laser}: projection shape {[H, W, C]} with {values.size} values, expected [H, W, 6]")
            if frame in written:
                raise SystemExit(f"frame {frame} laser {laser} appears twice in lidar_camera_projection")
            written.add(frame)
            values = np.ascontiguousarray(values, dtype="<f4")
            name = f"frame{frame:04d}_laser{laser}_campix.bin"
            with open(os.path.join(range_dir, name), "wb") as f:
                f.write(struct.pack("<8sqiiiii", b"PWCAMPX1", timestamp, frame, laser, H, W, C))
                f.write(values.tobytes())
            total_bytes += 36 + values.nbytes
            if max_frames is not None and len(written) >= num_frames:
                break
    return written, total_bytes


def write_range_images(fs, root, segment, out_dir, frame_of, lasers, max_frames=None):
    """Write one file per (frame, laser). Returns {laser: (H, W, C)}, the pairs written and the byte total.

    max_frames: write only frames 0 to max_frames - 1, and stop reading the
    lidar table as soon as all of those are written. None means every frame.
    """
    path = wod.require_table(fs, root, "lidar", segment)
    range_dir = os.path.join(out_dir, "range")
    os.makedirs(range_dir, exist_ok=True)

    columns = [wod.KEY_TIMESTAMP, wod.KEY_LASER, wod.LIDAR_VALUES, wod.LIDAR_SHAPE]
    shapes = {}
    written = set()
    total_bytes = 0
    num_frames = len(frame_of) if max_frames is None else min(max_frames, len(frame_of))
    wanted = num_frames * len(lasers)   # how many files there will be when nothing is missing
    with fs.open(path, "rb") as source:
        parquet = pq.ParquetFile(source)
        # batch_size=1: one row, which is one laser of one frame, is in memory
        # at a time. Only the four columns above are read from the file.
        for batch in parquet.iter_batches(batch_size=1, columns=columns):
            timestamp = batch.column(wod.KEY_TIMESTAMP)[0].as_py()
            laser = batch.column(wod.KEY_LASER)[0].as_py()
            shape = batch.column(wod.LIDAR_SHAPE)[0].as_py()
            values = batch.column(wod.LIDAR_VALUES).flatten().to_numpy(zero_copy_only=False)

            if timestamp not in frame_of:
                raise SystemExit(f"lidar row at timestamp {timestamp} has no row in vehicle_pose")
            frame = frame_of[timestamp]
            if frame >= num_frames:
                continue   # past the --frames limit
            H, W, C = shape
            if values.size != H * W * C:
                raise SystemExit(f"frame {frame} laser {laser}: {values.size} values, but shape {shape} needs {H * W * C}")
            if (frame, laser) in written:
                raise SystemExit(f"frame {frame} laser {laser} appears twice in the lidar table")
            written.add((frame, laser))
            if shapes.setdefault(laser, (H, W, C)) != (H, W, C):
                raise SystemExit(f"laser {laser} changes shape: {shapes[laser]} then {(H, W, C)}")

            values = np.ascontiguousarray(values, dtype="<f4")
            name = f"frame{frame:04d}_laser{laser}.bin"
            with open(os.path.join(range_dir, name), "wb") as f:
                f.write(struct.pack("<8sqiiiii", b"PWRANGE1", timestamp, frame, laser, H, W, C))
                f.write(values.tobytes())
            total_bytes += 36 + values.nbytes

            if laser == min(shapes) and frame % 20 == 0:
                print(f"  frame {frame} of {num_frames}", flush=True)
            if max_frames is not None and len(written) >= wanted:
                break   # everything asked for is written: do not read the rest of the table
    return shapes, written, total_bytes


def write_lidar_poses(fs, root, segment, out_dir, frame_of, max_frames=None):
    """Write one per-box pose file per (frame, laser) in lidar_pose. Returns the pairs written and the byte total.

    Same reading and stopping as write_range_images. Waymo has rows for the top laser only.
    """
    path = wod.require_table(fs, root, "lidar_pose", segment)
    range_dir = os.path.join(out_dir, "range")
    os.makedirs(range_dir, exist_ok=True)

    columns = [wod.KEY_TIMESTAMP, wod.KEY_LASER, wod.LIDAR_POSE_VALUES, wod.LIDAR_POSE_SHAPE]
    written = set()
    total_bytes = 0
    num_frames = len(frame_of) if max_frames is None else min(max_frames, len(frame_of))
    with fs.open(path, "rb") as source:
        parquet = pq.ParquetFile(source)
        for batch in parquet.iter_batches(batch_size=1, columns=columns):
            timestamp = batch.column(wod.KEY_TIMESTAMP)[0].as_py()
            laser = batch.column(wod.KEY_LASER)[0].as_py()
            shape = batch.column(wod.LIDAR_POSE_SHAPE)[0].as_py()
            values = batch.column(wod.LIDAR_POSE_VALUES).flatten().to_numpy(zero_copy_only=False)

            if timestamp not in frame_of:
                raise SystemExit(f"lidar_pose row at timestamp {timestamp} has no row in vehicle_pose")
            frame = frame_of[timestamp]
            if frame >= num_frames:
                continue   # past the --frames limit
            H, W, C = shape
            if C != 6 or values.size != H * W * C:
                raise SystemExit(f"frame {frame} laser {laser}: pose shape {shape} with {values.size} values, expected [H, W, 6]")
            if (frame, laser) in written:
                raise SystemExit(f"frame {frame} laser {laser} appears twice in the lidar_pose table")
            written.add((frame, laser))

            values = np.ascontiguousarray(values, dtype="<f4")
            name = f"frame{frame:04d}_laser{laser}_pose.bin"
            with open(os.path.join(range_dir, name), "wb") as f:
                f.write(struct.pack("<8sqiiiii", b"PWLPOSE1", timestamp, frame, laser, H, W, C))
                f.write(values.tobytes())
            total_bytes += 36 + values.nbytes
            if max_frames is not None and len(written) >= num_frames:
                break   # one laser has poses: everything asked for is written
    return written, total_bytes


def main():
    parser = argparse.ArgumentParser(description="Waymo v2 segment (Parquet) -> plain binary files. Layout: DATA_FORMAT.md")
    parser.add_argument("--input", required=True, help="folder holding lidar/, lidar_calibration/, lidar_pose/, lidar_box/, "
                        "camera_image/, camera_calibration/, lidar_camera_projection/, vehicle_pose/ (local, gs:// or s3://)")
    parser.add_argument("--segment", required=True, help="segment id: a file name in those folders, without .parquet")
    parser.add_argument("--out", required=True, help="local folder to write into (created if missing)")
    parser.add_argument("--frames", type=int, help="write range images and poses for the first N frames only (default: every frame)")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        raise SystemExit("--frames must be 1 or more")

    fs, root = wod.open_dataset(args.input)
    # Stop before creating anything if one of the eight tables is missing.
    for tag in ("lidar_calibration", "vehicle_pose", "lidar", "lidar_pose", "lidar_box",
                "camera_image", "camera_calibration", "lidar_camera_projection"):
        wod.require_table(fs, root, tag, args.segment)
    os.makedirs(args.out, exist_ok=True)

    lasers = write_calibration(fs, root, args.segment, args.out)
    print(f"calibration.bin: {len(lasers)} lasers {lasers}")

    frame_of = write_poses(fs, root, args.segment, args.out)
    print(f"poses.bin: {len(frame_of)} frames")

    num_boxes = write_boxes(fs, root, args.segment, args.out, frame_of)
    print(f"boxes.bin: {num_boxes} object boxes")

    sizes = write_camera_calibration(fs, root, args.segment, args.out)
    print(f"camera_calibration.bin: {len(sizes)} cameras, sizes {sizes}")

    shapes, written, total_bytes = write_range_images(fs, root, args.segment, args.out, frame_of,
                                                      lasers, args.frames)
    num_frames = len(frame_of) if args.frames is None else min(args.frames, len(frame_of))
    if args.frames is not None:
        print(f"--frames {args.frames}: range images for frames 0 to {num_frames - 1} only")
    for laser in sorted(shapes):
        H, W, C = shapes[laser]
        count = sum(1 for (_, l) in written if l == laser)
        print(f"range/: laser {laser}: {count} files, H {H}, W {W}, C {C}")
    print(f"range/: {len(written)} files, {total_bytes / 1e6:.1f} MB")

    pose_written, pose_bytes = write_lidar_poses(fs, root, args.segment, args.out, frame_of, args.frames)
    for laser in sorted({l for (_, l) in pose_written}):
        count = sum(1 for (_, l) in pose_written if l == laser)
        print(f"range/: laser {laser}: {count} per-box pose files")
    print(f"range/: {len(pose_written)} per-box pose files, {pose_bytes / 1e6:.1f} MB")

    pix_written, pix_bytes = write_camera_pixels(fs, root, args.segment, args.out, frame_of, args.frames)
    print(f"range/: laser 1: {len(pix_written)} Waymo pixel files, {pix_bytes / 1e6:.1f} MB")

    photo_written, photo_bytes = write_photos(fs, root, args.segment, args.out, frame_of, sizes, args.frames)
    for camera in sorted(sizes):
        count = sum(1 for (_, c) in photo_written if c == camera)
        print(f"camera/: camera {camera}: {count} photos, {sizes[camera][0]} x {sizes[camera][1]}")
    print(f"camera/: {len(photo_written)} photos, {photo_bytes / 1e6:.1f} MB")
    missing_photos = [(frame, c) for frame in range(num_frames) for c in sizes if (frame, c) not in photo_written]
    if missing_photos:
        print(f"WARNING: {len(missing_photos)} (frame, camera) pairs have no photo, first: {missing_photos[:5]}")

    # Say so if the three tables disagree about which frames and lasers exist.
    missing = [(frame, laser) for frame in range(num_frames) for laser in lasers
               if (frame, laser) not in written]
    if missing:
        print(f"WARNING: {len(missing)} (frame, laser) pairs have no range image, first: {missing[:5]}")
    extra = sorted(set(shapes) - set(lasers))
    if extra:
        print(f"WARNING: lasers {extra} have range images but no calibration")


if __name__ == "__main__":
    main()
