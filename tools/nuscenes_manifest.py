"""Build a rigload manifest for nuScenes (checked on v1.0-mini) from its JSON tables.

One row per keyframe and camera (404 x 6 = 2424 rows for mini), pairing the camera image
with the keyframe's LIDAR_TOP sweep (5 float32 per point: x, y, z, intensity, ring):

    T_cam_lidar = inv(C_cam) @ inv(E_cam) @ E_lidar @ C_lidar

C = sensor -> ego (calibrated_sensor), E = ego -> global (ego_pose) at that sensor's own
timestamp. Camera and LiDAR fire up to ~50 ms apart while the car moves, so the chain goes
through the global frame instead of a fixed sensor-to-sensor calibration.

nuScenes has no depth images, so each camera's depth PNG is rendered from the LiDAR with the
same rules as rigload's project_sparse (nearest point wins, 0 = no point), into
<root>/rigload_depth/. Pixel convention: integer pixel centres, as in the devkit's
view_points (u = x/z after K, no half-pixel shift).

Usage: python tools/nuscenes_manifest.py [--root data/nuscenes] [--version v1.0-mini]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from common import project_sparse  # noqa: E402  same projection rules as the Rust core

DEPTH_SCALE = 256.0  # uint16 / 256 = metres, up to 256 m (LIDAR_TOP reaches ~100 m)
CAMERAS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT",
           "CAM_FRONT_LEFT")


def quat_to_rot(q) -> np.ndarray:
    """Rotation matrix from a (w, x, y, z) quaternion (nuScenes order)."""
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def pose(record: dict) -> np.ndarray:
    """4x4 [R t; 0 1] from a calibrated_sensor or ego_pose record (child -> parent frame)."""
    t = np.eye(4)
    t[:3, :3] = quat_to_rot(record["rotation"])
    t[:3, 3] = record["translation"]
    return t


def t_cam_lidar(cam_sd: dict, lidar_sd: dict, calib: dict, ego: dict) -> np.ndarray:
    c_cam, e_cam = pose(calib[cam_sd["calibrated_sensor_token"]]), pose(ego[cam_sd["ego_pose_token"]])
    c_lid, e_lid = pose(calib[lidar_sd["calibrated_sensor_token"]]), pose(ego[lidar_sd["ego_pose_token"]])
    return np.linalg.inv(c_cam) @ np.linalg.inv(e_cam) @ e_lid @ c_lid


def build(root: Path, version: str) -> list[dict]:
    tables = {n: json.loads((root / version / f"{n}.json").read_text(encoding="utf-8"))
              for n in ("scene", "sample", "sample_data", "calibrated_sensor", "sensor",
                        "ego_pose")}
    calib = {c["token"]: c for c in tables["calibrated_sensor"]}
    ego = {e["token"]: e for e in tables["ego_pose"]}
    channel = {s["token"]: s["channel"] for s in tables["sensor"]}
    scene_name = {s["token"]: s["name"] for s in tables["scene"]}
    keyframes: dict[str, dict[str, dict]] = {}  # sample token -> channel -> sample_data
    for sd in tables["sample_data"]:
        if sd["is_key_frame"]:
            ch = channel[calib[sd["calibrated_sensor_token"]]["sensor_token"]]
            keyframes.setdefault(sd["sample_token"], {})[ch] = sd

    rows = []
    samples = sorted(tables["sample"], key=lambda s: (scene_name[s["scene_token"]], s["timestamp"]))
    for n, sample in enumerate(samples):
        sds = keyframes[sample["token"]]
        lidar_sd = sds["LIDAR_TOP"]
        points = np.fromfile(root / lidar_sd["filename"], dtype="<f4").reshape(-1, 5)
        for cam in CAMERAS:
            sd = sds[cam]
            k = np.array(calib[sd["calibrated_sensor_token"]]["camera_intrinsic"])
            t = t_cam_lidar(sd, lidar_sd, calib, ego)
            depth_rel = f"rigload_depth/{cam}/{Path(sd['filename']).stem}.png"
            (root / depth_rel).parent.mkdir(parents=True, exist_ok=True)
            depth = project_sparse(points, t, k, sd["width"], sd["height"], DEPTH_SCALE)
            Image.fromarray(depth).save(root / depth_rel)
            rows.append({
                "id": f"{scene_name[sample['scene_token']]}_{sample['token'][:8]}_{cam}",
                "rgb": sd["filename"],
                "depth": depth_rel,
                "lidar": lidar_sd["filename"],
                "lidar_dims": 5,
                "width": sd["width"],
                "height": sd["height"],
                "K": k.tolist(),
                "T_cam_lidar": t.tolist(),
                "depth_scale": DEPTH_SCALE,
                # extra fields (ignored by the loaders), for tracing a row back to nuScenes
                "sample_token": sample["token"],
                "camera": cam,
                "cam_lidar_dt_ms": (sd["timestamp"] - lidar_sd["timestamp"]) / 1e3,
            })
        if n % 50 == 0:
            print(f"{n}/{len(samples)} keyframes", flush=True)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default=str(ROOT / "data" / "nuscenes"))
    p.add_argument("--version", default="v1.0-mini")
    a = p.parse_args()
    root = Path(a.root)
    rows = build(root, a.version)
    out = root / "manifest.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
