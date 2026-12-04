"""Score Waymo v2 training segments from the small tables only (stats, vehicle_pose, lidar_box).

    python experiments/gsplat/score_segments.py --count 120 --out <folder>

Reads gs://waymo_open_dataset_v_2_0_1/training/{stats,vehicle_pose,lidar_box}/<segment>.parquet
for the first --count segments in name order (needs the user's gcloud login).
Per segment: time of day and weather of every frame; from the vehicle poses the
path length, speed per frame (position change / time change), mean and minimum
speed, longest stop (speed < STOP_SPEED) and net heading change; from lidar_box
the objects and how many move (any frame with speed > MOVING_SPEED).
Hard filters (the user's rules, 2026-11-29): every frame 'Day' and 'sunny' (the
only dry value; there is no 'overcast'); mean speed 5-10 m/s; never below
STOP_SPEED (stricter than 'no stop over 2 s').
Ranking among those that pass: a turn of at least TURN_DEG first, then the fewest
moving objects, then the larger turn.
Writes <out>/segments_scored.csv (every scored segment) and prints the top 5.
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import gcsfs
import numpy as np
import pyarrow.parquet as pq

BUCKET = "waymo_open_dataset_v_2_0_1/training"
STOP_SPEED = 0.5     # m/s
MOVING_SPEED = 1.0   # m/s, an object counts as moving above this in any frame
TURN_DEG = 30.0


def read(fs, table, segment, columns):
    with fs.open(f"{BUCKET}/{table}/{segment}.parquet") as f:
        return pq.read_table(f, columns=columns).to_pandas()


def score(fs, segment):
    st = read(fs, "stats", segment, ["key.frame_timestamp_micros", "[StatsComponent].time_of_day",
                                       "[StatsComponent].weather", "[StatsComponent].location"])
    vp = read(fs, "vehicle_pose", segment, ["key.frame_timestamp_micros",
                                             "[VehiclePoseComponent].world_from_vehicle.transform"])
    lb = read(fs, "lidar_box", segment, ["key.laser_object_id", "[LiDARBoxComponent].speed.x",
                                          "[LiDARBoxComponent].speed.y", "[LiDARBoxComponent].type"])
    vp = vp.sort_values("key.frame_timestamp_micros")
    M = np.stack(vp["[VehiclePoseComponent].world_from_vehicle.transform"].to_numpy()).reshape(-1, 4, 4)
    t = vp["key.frame_timestamp_micros"].to_numpy() / 1e6
    pos = M[:, :3, 3]
    step = np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1)
    speed = step / np.diff(t)
    stopped = speed < STOP_SPEED
    longest_stop, run = 0.0, 0.0
    for s, dt in zip(stopped, np.diff(t)):
        run = run + dt if s else 0.0
        longest_stop = max(longest_stop, run)
    yaw = np.unwrap(np.arctan2(M[:, 1, 0], M[:, 0, 0]))
    sp = np.hypot(lb["[LiDARBoxComponent].speed.x"], lb["[LiDARBoxComponent].speed.y"])
    lb = lb.assign(sp=sp)
    per_object = lb.groupby("key.laser_object_id")["sp"].max()
    return dict(
        segment=segment, frames=len(vp), location=st["[StatsComponent].location"].iloc[0],
        day=bool((st["[StatsComponent].time_of_day"] == "Day").all()),
        sunny=bool((st["[StatsComponent].weather"] == "sunny").all()),
        weather=",".join(sorted(set(st["[StatsComponent].weather"]))),
        time_of_day=",".join(sorted(set(st["[StatsComponent].time_of_day"]))),
        distance_m=float(step.sum()), mean_speed=float(speed.mean()), min_speed=float(speed.min()),
        max_speed=float(speed.max()), longest_stop_s=float(longest_stop),
        turn_deg=float(np.degrees(abs(yaw[-1] - yaw[0]))),
        objects=int(len(per_object)), moving_objects=int((per_object > MOVING_SPEED).sum()),
        speed_profile=" ".join(f"{v:.1f}" for v in speed[::20]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=120)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fs = gcsfs.GCSFileSystem()
    segs = sorted(p.split("/")[-1][:-len(".parquet")] for p in fs.ls(f"{BUCKET}/stats") if p.endswith(".parquet"))
    segs = segs[:a.count]
    rows = []
    with ThreadPoolExecutor(8) as pool:
        for r in pool.map(lambda s: score(fs, s), segs):
            rows.append(r)
    import pandas as pd
    df = pd.DataFrame(rows)
    df["passes"] = df.day & df.sunny & (df.mean_speed >= 5) & (df.mean_speed <= 10) & (df.min_speed >= STOP_SPEED)
    df["has_turn"] = df.turn_deg >= TURN_DEG
    ranked = df[df.passes].sort_values(["has_turn", "moving_objects", "turn_deg"], ascending=[False, True, False])
    df.to_csv(os.path.join(a.out, "segments_scored.csv"), index=False)
    ranked.to_csv(os.path.join(a.out, "segments_ranked.csv"), index=False)
    print(f"scored {len(df)} segments; day {int(df.day.sum())}, sunny {int(df.sunny.sum())}, "
          f"mean speed 5-10 {int(((df.mean_speed >= 5) & (df.mean_speed <= 10)).sum())}, "
          f"never below {STOP_SPEED} m/s {int((df.min_speed >= STOP_SPEED).sum())}; all filters {int(df.passes.sum())}")
    cols = ["segment", "location", "distance_m", "mean_speed", "min_speed", "max_speed", "turn_deg",
            "moving_objects", "objects", "speed_profile"]
    print(ranked[cols].head(5).to_string(index=False, float_format=lambda v: f"{v:.1f}"))


if __name__ == "__main__":
    main()
