"""Step 7: what each step from a rigload batch to a normalized GPU tensor costs.

Per batch (augmented, 640x192, batch 32, with LiDAR): torch.from_numpy (no copy), pin_memory
(one copy), host->GPU transfer from pinned vs. pageable memory, and the GPU-side
permute + float + normalize. For contrast, the option not chosen: normalizing to float32 NCHW
on the CPU (4x the bytes to pin and transfer). Writes bench/results/handoff.json.

Usage: python bench/handoff.py [--manifest ...] [--batches 30]
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

import rigload
from bench import ROOT, disable_power_throttling, environment


def timed(fn, sync=False):
    if sync:
        torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    if sync:
        torch.cuda.synchronize()
    return out, (time.perf_counter() - t) * 1e3


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default=str(ROOT / "data" / "synthetic" / "manifest_1k.jsonl"))
    p.add_argument("--batches", type=int, default=30)
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs CUDA")
    disable_power_throttling()
    dev = torch.device("cuda")
    loader = rigload.Loader(a.manifest, batch_size=32, num_threads=8, augment=True, lidar=True)
    it = itertools.chain.from_iterable(itertools.repeat(loader))  # run into further epochs
    big = ("rgb", "depth", "depth_sparse", "points")
    rows = []
    for i in range(a.batches + 5):  # first 5: CUDA context, caching allocators warm up
        b = next(it)
        r = {"mb": {k: b[k].nbytes / 1e6 for k in big}}
        t, r["from_numpy_ms"] = timed(lambda: rigload.to_torch(b))
        pinned, r["pin_memory_ms"] = timed(lambda: {k: t[k].pin_memory() for k in big})
        _, r["h2d_pinned_ms"] = timed(
            lambda: [pinned[k].to(dev, non_blocking=True) for k in big], sync=True)
        _, r["h2d_pageable_ms"] = timed(lambda: [t[k].to(dev) for k in big], sync=True)
        g = pinned["rgb"].to(dev, non_blocking=True)
        _, r["gpu_normalize_ms"] = timed(
            lambda: g.permute(0, 3, 1, 2).float().div_(255).sub_(0.5).div_(0.25), sync=True)
        f32, r["cpu_normalize_f32_ms"] = timed(lambda: torch.from_numpy(
            np.ascontiguousarray(b["rgb"].transpose(0, 3, 1, 2), dtype=np.float32) / 255))
        f32p, r["pin_memory_f32_ms"] = timed(lambda: f32.pin_memory())
        _, r["h2d_pinned_f32_ms"] = timed(lambda: f32p.to(dev, non_blocking=True), sync=True)
        if i >= 5:
            rows.append(r)

    keys = [k for k in rows[0] if k.endswith("_ms")]
    summary = {k: {"median": statistics.median(r[k] for r in rows),
                   "min": min(r[k] for r in rows), "max": max(r[k] for r in rows)} for k in keys}
    mb = {k: statistics.median(r["mb"][k] for r in rows) for k in big}
    total = sum(mb.values())
    summary["batch_mb"] = mb
    summary["pin_gb_per_s"] = total / summary["pin_memory_ms"]["median"]
    summary["h2d_pinned_gb_per_s"] = total / summary["h2d_pinned_ms"]["median"]
    summary["h2d_pageable_gb_per_s"] = total / summary["h2d_pageable_ms"]["median"]
    env = environment()  # records power_plugged: battery runs are not comparable
    env["gpu"] = torch.cuda.get_device_name()
    report = {"env": env, "config": {"manifest": a.manifest, "batch_size": 32,
                                     "output_size": [640, 192], "lidar": True,
                                     "timed_batches": a.batches, "num_threads": 8},
              "summary": summary}
    out = ROOT / "bench" / "results" / "handoff.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"batch {total:.1f} MB ({', '.join(f'{k} {v:.1f}' for k, v in mb.items())})")
    for k in keys:
        s = summary[k]
        print(f"{k:24s} {s['median']:8.3f} ms  ({s['min']:.3f}-{s['max']:.3f})")
    for k in ("pin_gb_per_s", "h2d_pinned_gb_per_s", "h2d_pageable_gb_per_s"):
        print(f"{k:24s} {summary[k]:8.2f} GB/s")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
