"""Names and paths of the Waymo Open Dataset v2 tables. Shared by convert.py
and inspect_segment.py so both spell the column names the same way.

The dataset is a folder of table folders, one Parquet file per segment:

    <input>/lidar/<segment>.parquet
    <input>/lidar_calibration/<segment>.parquet
    <input>/lidar_pose/<segment>.parquet
    <input>/lidar_box/<segment>.parquet
    <input>/camera_image/<segment>.parquet
    <input>/camera_calibration/<segment>.parquet
    <input>/lidar_camera_projection/<segment>.parquet
    <input>/vehicle_pose/<segment>.parquet

<input> can be a local folder, gs://bucket/folder or s3://bucket/folder.
"""

import fsspec

# Key columns: the same names in every table.
KEY_SEGMENT = "key.segment_context_name"
KEY_TIMESTAMP = "key.frame_timestamp_micros"
KEY_LASER = "key.laser_name"

# lidar: one row per (frame, laser).
LIDAR_VALUES = "[LiDARComponent].range_image_return1.values"   # flat list of float32
LIDAR_SHAPE = "[LiDARComponent].range_image_return1.shape"     # [H, W, C]

# lidar_calibration: one row per laser.
CALIB_EXTRINSIC = "[LiDARCalibrationComponent].extrinsic.transform"        # 16 doubles
CALIB_BEAM_MIN = "[LiDARCalibrationComponent].beam_inclination.min"
CALIB_BEAM_MAX = "[LiDARCalibrationComponent].beam_inclination.max"
CALIB_BEAM_VALUES = "[LiDARCalibrationComponent].beam_inclination.values"  # list of doubles, or null

# lidar_pose: one row per (frame, laser), top laser only. Per box: roll, pitch,
# yaw (radians), x, y, z (metres), vehicle -> world. Zeros where there is no return.
LIDAR_POSE_VALUES = "[LiDARPoseComponent].range_image_return1.values"   # flat list of float32
LIDAR_POSE_SHAPE = "[LiDARPoseComponent].range_image_return1.shape"     # [H, W, 6]

# vehicle_pose: one row per frame.
POSE_TRANSFORM = "[VehiclePoseComponent].world_from_vehicle.transform"     # 16 doubles

# lidar_box: one row per (frame, labelled object). Vehicle frame of that frame,
# Waymo axes. Size x is the length (along heading), y the width, z the height;
# centre z is the middle of the box. Heading: radians about +z (up), 0 = +x.
KEY_OBJECT = "key.laser_object_id"                                  # string, same in every frame
BOX_CENTER = ["[LiDARBoxComponent].box.center.x", "[LiDARBoxComponent].box.center.y",
              "[LiDARBoxComponent].box.center.z"]                    # metres, doubles
BOX_SIZE = ["[LiDARBoxComponent].box.size.x", "[LiDARBoxComponent].box.size.y",
            "[LiDARBoxComponent].box.size.z"]                        # metres, doubles
BOX_HEADING = "[LiDARBoxComponent].box.heading"                     # radians, double
BOX_TYPE = "[LiDARBoxComponent].type"                               # int8: 1 vehicle, 2 pedestrian, 3 sign, 4 cyclist
BOX_NUM_POINTS = "[LiDARBoxComponent].num_lidar_points_in_box"      # int64
BOX_NUM_TOP_POINTS = "[LiDARBoxComponent].num_top_lidar_points_in_box"   # int64

# camera_image: one row per (frame, camera). JPEG bytes and when / where the photo was taken.
KEY_CAMERA = "key.camera_name"                                          # int8, 1 to 5
CAMERA_IMAGE = "[CameraImageComponent].image"                           # JPEG bytes
CAMERA_POSE = "[CameraImageComponent].pose.transform"                   # 16 doubles, vehicle -> world at the photo
CAMERA_TIMES = ["[CameraImageComponent].pose_timestamp",                # seconds, doubles
                "[CameraImageComponent].rolling_shutter_params.shutter",
                "[CameraImageComponent].rolling_shutter_params.camera_trigger_time",
                "[CameraImageComponent].rolling_shutter_params.camera_readout_done_time"]

# camera_calibration: one row per camera, no timestamp.
CAMCAL_INTRINSIC = [f"[CameraCalibrationComponent].intrinsic.{k}"
                    for k in ("f_u", "f_v", "c_u", "c_v", "k1", "k2", "p1", "p2", "k3")]   # doubles
CAMCAL_EXTRINSIC = "[CameraCalibrationComponent].extrinsic.transform"   # 16 doubles, camera -> vehicle
CAMCAL_WIDTH = "[CameraCalibrationComponent].width"                     # int32
CAMCAL_HEIGHT = "[CameraCalibrationComponent].height"                   # int32
CAMCAL_SHUTTER_DIRECTION = "[CameraCalibrationComponent].rolling_shutter_direction"   # int8

# lidar_camera_projection: one row per (frame, laser). Per range-image box:
# camera, x, y, second camera, x, y (camera 0: none; x, y in pixels).
CAMPROJ_VALUES = "[LiDARCameraProjectionComponent].range_image_return1.values"   # flat list of float32
CAMPROJ_SHAPE = "[LiDARCameraProjectionComponent].range_image_return1.shape"     # [H, W, 6]


def open_dataset(input_path):
    """Turn the --input text into (filesystem, folder path).

    fsspec picks the filesystem from the prefix: none = local disk, gs:// =
    Google Cloud Storage (needs gcsfs), s3:// = Amazon S3 (needs s3fs). Login is
    whatever that library finds on the machine; nothing here is specific to
    Colab, AWS or a laptop.
    """
    fs, root = fsspec.core.url_to_fs(input_path)
    return fs, root.rstrip("/")


def table_path(root, tag, segment):
    """Path of one table's file for one segment."""
    return f"{root}/{tag}/{segment}.parquet"


def require_table(fs, root, tag, segment):
    """Return the table's path, or stop with a message that says what was tried."""
    path = table_path(root, tag, segment)
    if not fs.exists(path):
        raise SystemExit(
            f"Not found: {path}\n"
            f"--input must be the folder that holds lidar/, lidar_calibration/, lidar_pose/, "
            f"lidar_box/, camera_image/, camera_calibration/, lidar_camera_projection/ and vehicle_pose/, and --segment a file name in them without .parquet."
        )
    return path
