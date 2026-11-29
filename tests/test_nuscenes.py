"""Step 8 on real data: nuScenes mini through rigload. Skipped unless the dataset and its
manifest exist (docs/DATA.md, then python tools/nuscenes_manifest.py); never in CI."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

import rigload

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "nuscenes" / "manifest.jsonl"
pytestmark = pytest.mark.skipif(not MANIFEST.is_file(), reason="nuScenes mini not set up")


def rows():
    return [json.loads(line) for line in MANIFEST.read_text().splitlines()]


def test_manifest_has_every_keyframe_and_camera():
    r = rows()
    assert len(r) == 404 * 6 and len({x["id"] for x in r}) == len(r)
    assert all(x["lidar_dims"] == 5 and (x["width"], x["height"]) == (1600, 900) for x in r)
    # LiDAR and camera fire at different times; T_cam_lidar goes through the ego poses
    assert max(abs(x["cam_lidar_dt_ms"]) for x in r) > 20


def test_rust_projection_reproduces_the_python_depth_pngs():
    """Without augmentation, rigload's re-projection of the 5-value points (Rust) must equal
    the depth PNGs tools/nuscenes_manifest.py rendered (NumPy), pixel for pixel."""
    b = next(iter(rigload.Loader(MANIFEST, batch_size=12, shuffle=False, lidar=True)))
    assert b["points"].shape[1] == 5
    assert np.array_equal(b["depth_sparse"], b["depth"])
    assert (b["depth"] > 0).sum(axis=(1, 2)).min() > 1000


def test_augmented_points_land_on_the_image_path_depth():
    """Augmented (704x256): batch["depth"] went through the image path (crop, nearest-exact
    resize, flip of the stored PNG), the points through the 3D path (flip, yaw, scale, T').
    Where both have a value they must agree, though the resize picks a neighbouring pixel's
    point now and then, hence a median and not a max."""
    loader = rigload.Loader(MANIFEST, batch_size=16, seed=4, augment=True, out_size=(704, 256),
                            lidar=True)
    b = next(iter(loader))
    s, d = b["depth_sparse"].astype(float), b["depth"].astype(float)
    both = (s > 0) & (d > 0)
    rel = np.abs(s[both] - d[both]) / d[both]
    print(f"{both.sum()} pixels, median rel diff {np.median(rel):.4%}, "
          f"within 2 %: {(rel < 0.02).mean():.1%}")
    assert both.sum() > 5_000  # measured 9908 for these 16 samples
    assert np.median(rel) < 0.001 and (rel < 0.02).mean() > 0.95  # measured 0 and 100 %


def test_torchvision_baseline_reads_the_same_rows():
    pytest.importorskip("torchvision")
    sys.path.insert(0, str(ROOT / "bench"))
    from baseline_torch import TorchvisionRGBD

    ds = TorchvisionRGBD(str(MANIFEST), seed=4, lidar=True, out_size=(704, 256))
    s = ds[0]
    assert s["rgb"].shape == (3, 256, 704) and s["points"].shape[1] == 5
    assert (s["depth_sparse"].numpy() > 0).sum() > 500  # torch has no > for uint16 on CPU
