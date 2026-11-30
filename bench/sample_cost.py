"""Single-threaded cost of one augmented sample in the torchvision baseline, with and without
LiDAR, so the LiDAR share can be compared with rigload's stage profile
(crates/rigload-core/examples/stage_profile.rs).

Usage: python bench/sample_cost.py --manifest M [--out-size W,H] [--n 200] [--passes 3]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from baseline_torch import TorchvisionRGBD  # noqa: E402
from bench import environment  # noqa: E402
from common import read_manifest  # noqa: E402

torch.set_num_threads(1)  # like one DataLoader worker


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-size", default="704,256")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--passes", type=int, default=3)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    size = tuple(int(v) for v in a.out_size.split(","))

    rows = read_manifest(a.manifest)[: a.n]
    for r in rows:  # warm the page cache
        for key in ("rgb", "depth", "lidar"):
            Path(r[key]).read_bytes()
    points = [Path(r["lidar"]).stat().st_size // (4 * r.get("lidar_dims", 4)) for r in rows]
    results = {"points_per_sample_median": int(np.median(points))}
    for lidar in (False, True):
        ds = TorchvisionRGBD(a.manifest, seed=0, lidar=lidar, out_size=size)
        ds[0]
        per_pass = []
        for _ in range(a.passes):
            t0 = time.perf_counter()
            for i in range(len(rows)):
                ds[i]
            per_pass.append((time.perf_counter() - t0) * 1e3 / len(rows))
        results["with_lidar" if lidar else "camera_only"] = float(np.median(per_pass))
        print(f"lidar={lidar}: {np.median(per_pass):.2f} ms/sample", flush=True)
    results["lidar_ms"] = results["with_lidar"] - results["camera_only"]
    print(f"{results['points_per_sample_median']} points/sample, LiDAR adds "
          f"{results['lidar_ms']:.2f} ms")
    report = {"env": environment(),
              "config": {"manifest": a.manifest, "n": len(rows), "passes": a.passes,
                         "output_size": list(size), "threads": "1 (torch.set_num_threads(1))"},
              "results": results}
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
