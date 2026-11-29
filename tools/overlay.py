"""Overlays for checking calibration by eye: LiDAR depth as coloured dots over the camera image,
before (full resolution, no augmentation) and after rigload's augmentation (crop, resize, flip,
yaw, scale). If K or T_cam_lidar were wrong, dots would miss poles, cars and kerbs.

Top: the original image with the points projected through the manifest's K and T_cam_lidar.
Bottom: an augmented batch's rgb with its depth_sparse (points moved in 3D, then projected
with the updated K and T_cam_lidar), so it checks the 3D path against the image path.
Colour: near = red, far = blue (0-60 m). Images are written to data/overlays/ (derived from
licensed data, so never committed).

Usage: python tools/overlay.py [--manifest data/nuscenes/manifest.jsonl] [--n 12]
"""

from __future__ import annotations

import argparse
import colorsys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import rigload

ROOT = Path(__file__).resolve().parents[1]


def draw_depth(rgb: np.ndarray, depth: np.ndarray, depth_scale: float, radius: int) -> Image.Image:
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    v, u = np.nonzero(depth)
    metres = depth[v, u] / depth_scale
    for x, y, m in zip(u, v, metres):
        r, g, b = colorsys.hsv_to_rgb(min(m / 60.0, 1.0) * 0.66, 1.0, 1.0)
        draw.ellipse([x - radius, y - radius, x + radius, y + radius],
                     fill=(int(r * 255), int(g * 255), int(b * 255)))
    return img


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default=str(ROOT / "data" / "nuscenes" / "manifest.jsonl"))
    p.add_argument("--n", type=int, default=12, help="rows: the first keyframe's 6 cameras, then spread")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    src = Path(a.manifest)
    lines = src.read_text(encoding="utf-8").splitlines()
    picks = list(range(6)) + list(range(6, len(lines), max(1, len(lines) // max(1, a.n - 6))))
    picks = picks[: a.n]
    sel = src.with_name("manifest_overlay.jsonl")  # next to the original: relative paths hold
    sel.write_text("".join(lines[i] + "\n" for i in picks), encoding="utf-8")

    kw = dict(batch_size=len(picks), shuffle=False, lidar=True)
    plain = next(iter(rigload.Loader(sel, **kw)))
    aug = next(iter(rigload.Loader(sel, augment=True, out_size=(704, 256), seed=a.seed, **kw)))
    out = ROOT / "data" / "overlays"
    out.mkdir(parents=True, exist_ok=True)
    for j, sid in enumerate(plain["ids"]):
        top = draw_depth(plain["rgb"][j], plain["depth_sparse"][j], plain["depth_scale"][j], 3)
        top = top.resize((800, 450))
        bottom = draw_depth(aug["rgb"][j], aug["depth_sparse"][j], aug["depth_scale"][j], 1)
        sheet = Image.new("RGB", (800, 450 + 8 + bottom.height), "white")
        sheet.paste(top, (0, 0))
        sheet.paste(bottom, ((800 - bottom.width) // 2, 458))
        sheet.save(out / f"{j:02d}_{sid}.png")
    print(f"{len(picks)} overlays -> {out}")


if __name__ == "__main__":
    main()
