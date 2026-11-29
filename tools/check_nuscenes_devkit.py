"""One-off: does tools/nuscenes_manifest.py project LiDAR into cameras exactly like the official
nuscenes-devkit? Run in a separate venv with `pip install nuscenes-devkit` (it is not a
rigload dependency; its pins could clash with the project's torch/numpy):

    python tools/check_nuscenes_devkit.py [--root data/nuscenes] [--n 60]

For every n-th manifest row, the devkit's own chain (the steps of
NuScenesExplorer.map_pointcloud_to_image: LidarPointCloud, pyquaternion rotations, LiDAR ->
ego -> global -> ego at camera time -> camera, view_points with K) vs. our single
T_cam_lidar and K, compared point by point. Its final in-image filter is left out: points on
the image edge can fall either side of it after the devkit's four separate float steps.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud
from nuscenes.utils.geometry_utils import view_points
from pyquaternion import Quaternion

p = argparse.ArgumentParser()
p.add_argument("--root", default=str(Path(__file__).resolve().parents[1] / "data" / "nuscenes"))
p.add_argument("--n", type=int, default=60, help="rows to check, spread over the manifest")
a = p.parse_args()

nusc = NuScenes(version="v1.0-mini", dataroot=a.root, verbose=False)
rows = [json.loads(line) for line in (Path(a.root) / "manifest.jsonl").read_text().splitlines()]


def devkit_projection(lidar_tok: str, cam_tok: str, float64: bool):
    """map_pointcloud_to_image's transform steps, without its final filter. The devkit keeps
    points in float32 and rounds after every step (also in the global frame, ~1 km from the
    origin); float64=True runs the same steps without that rounding."""
    lidar, cam = nusc.get("sample_data", lidar_tok), nusc.get("sample_data", cam_tok)
    pc = LidarPointCloud.from_file(str(Path(a.root) / lidar["filename"]))
    if float64:
        pc.points = pc.points.astype(np.float64)
    cs = nusc.get("calibrated_sensor", lidar["calibrated_sensor_token"])
    pc.rotate(Quaternion(cs["rotation"]).rotation_matrix)
    pc.translate(np.array(cs["translation"]))
    ep = nusc.get("ego_pose", lidar["ego_pose_token"])
    pc.rotate(Quaternion(ep["rotation"]).rotation_matrix)
    pc.translate(np.array(ep["translation"]))
    ep = nusc.get("ego_pose", cam["ego_pose_token"])
    pc.translate(-np.array(ep["translation"]))
    pc.rotate(Quaternion(ep["rotation"]).rotation_matrix.T)
    cs = nusc.get("calibrated_sensor", cam["calibrated_sensor_token"])
    pc.translate(-np.array(cs["translation"]))
    pc.rotate(Quaternion(cs["rotation"]).rotation_matrix.T)
    z = pc.points[2, :]
    uv = view_points(pc.points[:3, :], np.array(cs["camera_intrinsic"]), normalize=True)
    return uv[:2].T, z


worst = {(prec, key): 0.0 for prec in ("float64", "float32") for key in ("du", "dv", "dz")}
checked = points = 0
for row in rows[:: max(1, len(rows) // a.n)]:
    sample = nusc.get("sample", row["sample_token"])
    toks = sample["data"]["LIDAR_TOP"], sample["data"][row["camera"]]

    raw = np.fromfile(Path(a.root) / row["lidar"], dtype="<f4").reshape(-1, 5)
    t, k = np.array(row["T_cam_lidar"]), np.array(row["K"])
    cam = raw[:, :3].astype(np.float64) @ t[:3, :3].T + t[:3, 3]
    z = cam[:, 2]
    front = z > 1.0  # the devkit's min_dist; behind the camera u, v are meaningless
    uv = (cam[front] @ k.T)[:, :2] / z[front, None]
    in_image = (uv[:, 0] >= 0) & (uv[:, 0] < row["width"]) & (uv[:, 1] >= 0) & (uv[:, 1] < row["height"])
    for prec in ("float64", "float32"):
        uv_dk, z_dk = devkit_projection(*toks, float64=prec == "float64")
        assert len(z_dk) == len(raw)
        d = np.abs(uv - uv_dk[front])[in_image]
        worst[prec, "du"] = max(worst[prec, "du"], float(d[:, 0].max()))
        worst[prec, "dv"] = max(worst[prec, "dv"], float(d[:, 1].max()))
        worst[prec, "dz"] = max(worst[prec, "dz"], float(np.abs(z - z_dk).max()))
    checked += 1
    points += int(in_image.sum())

print(f"{checked} camera samples, {points} in-image points compared one to one")
for prec in ("float64", "float32"):
    print(f"  vs devkit steps in {prec}: max |du| {worst[prec, 'du']:.2e} px, "
          f"max |dv| {worst[prec, 'dv']:.2e} px, max |dz| {worst[prec, 'dz']:.2e} m")
assert max(worst["float64", "du"], worst["float64", "dv"]) < 1e-6, worst
assert worst["float64", "dz"] < 1e-9, worst
print("OK: identical to the devkit's math (float64); the float32 gap is the devkit's rounding")
