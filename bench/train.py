"""Step 10: end-to-end training with each loader on the GPU. Model: ResNet-18 encoder + a
Monodepth2-style U-Net decoder (random init), predicting metric depth from RGB, supervised by
the LiDAR depth (masked L1, 0 = no LiDAR return). Batches go through the same bench.py loader
factory as the throughput benchmarks.

Measures, over the timed steps: samples/s, step time p50/p99 (synchronized), the share of each
step spent waiting for data, GPU utilization (pynvml, sampled every 50 ms), CPU % and peak RSS.

Usage: python bench/train.py --loader rigload --workers 16 [--cpus 0,2,4,6] [--lidar] --out X.json
"""

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import bench  # noqa: E402  (loader factory, environment(), power-throttling opt-out)

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


class DepthNet(nn.Module):
    """ResNet-18 encoder, U-Net decoder with skip connections (Monodepth2 layout, one scale)."""

    def __init__(self):
        super().__init__()
        r = resnet18(weights=None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)  # /2, 64
        self.enc = nn.ModuleList([nn.Sequential(r.maxpool, r.layer1), r.layer2, r.layer3,
                                  r.layer4])  # /4 64, /8 128, /16 256, /32 512
        chans, skips = [256, 128, 64, 32, 16], [256, 128, 64, 64, 0]
        ins = [512] + chans[:-1]
        self.up = nn.ModuleList(nn.Sequential(nn.Conv2d(i + s, c, 3, padding=1), nn.ELU())
                                for i, s, c in zip(ins, skips, chans))
        self.head = nn.Conv2d(16, 1, 3, padding=1)

    def forward(self, x):
        feats = [self.stem(x)]
        for layer in self.enc:
            feats.append(layer(feats[-1]))
        y, skips = feats[-1], feats[-2::-1] + [None]
        for up, skip in zip(self.up, skips):
            y = F.interpolate(y, scale_factor=2, mode="nearest")
            y = up(y if skip is None else torch.cat([y, skip], 1))
        return 80 * torch.sigmoid(self.head(y))  # metres, nuScenes LiDAR reaches ~80 m


def to_gpu(batch, loader: str, lidar: bool):
    """Any loader's batch -> (normalized NCHW float image, metric depth target (B,1,H,W))."""
    if loader == "dali":  # GPU TensorLists: rgb (B,H,W,3) uint8, depth (B,H,W,1) uint16
        # DALI writes on its own CUDA stream and recycles its output buffers: wait for it and
        # copy, as DALI's own PyTorch iterator does (a zero-copy view raced with DALI).
        torch.cuda.synchronize()
        rgb = torch.from_dlpack(batch[0].as_tensor()).clone().permute(0, 3, 1, 2)
        depth = torch.from_dlpack(batch[1].as_tensor()).clone().permute(0, 3, 1, 2)
        scale = torch.full((rgb.shape[0],), 256.0, device="cuda")  # nuScenes depth PNGs
    elif loader == "rigload":  # NumPy: rgb (B,H,W,3), depth / depth_sparse (B,H,W)
        rgb = torch.from_numpy(batch["rgb"]).cuda(non_blocking=True).permute(0, 3, 1, 2)
        d = batch["depth_sparse"] if lidar else batch["depth"]
        depth = torch.from_numpy(d).cuda(non_blocking=True).unsqueeze(1)
        scale = torch.from_numpy(batch["depth_scale"]).cuda()
    else:  # torchvision / SPDL: torch tensors, rgb (B,3,H,W), depth (B,1,H,W)
        rgb = batch["rgb"].cuda(non_blocking=True)
        depth = (batch["depth_sparse"].unsqueeze(1) if lidar else batch["depth"]).cuda()
        scale = (batch["depth_scale"] if lidar else torch.full((rgb.shape[0],), 256.0)).cuda()
    # NHWC sources (rigload, DALI) would otherwise stay channels_last after the permute, which
    # hits cuDNN's slow Windows path (see the model comment in main); this is one GPU copy.
    img = ((rgb.float() - MEAN.cuda()) / STD.cuda()).contiguous()
    target = depth.to(torch.int32).float() / scale.float().view(-1, 1, 1, 1)
    return img, target


class GpuMonitor(threading.Thread):
    """GPU utilization (%) every 50 ms while `active` is set."""

    def __init__(self):
        super().__init__(daemon=True)
        import pynvml

        pynvml.nvmlInit()
        self.nvml, self.h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
        self.samples, self.active, self.halt = [], threading.Event(), threading.Event()

    def run(self):
        while not self.halt.is_set():
            if self.active.is_set():
                self.samples.append(self.nvml.nvmlDeviceGetUtilizationRates(self.h).gpu)
            self.halt.wait(0.05)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--loader", choices=["rigload", "torchvision", "spdl", "dali"], required=True)
    p.add_argument("--manifest", default=str(ROOT / "data" / "nuscenes" / "manifest.jsonl"))
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--cpus", help="pin the process (and its workers) to these logical CPUs")
    p.add_argument("--lidar", action="store_true", help="supervise with depth re-projected "
                   "from the augmented LiDAR points (rigload / torchvision only)")
    p.add_argument("--out-size", default="704,256",
                   help="width,height; 352,128 is the faster-GPU proxy (GPU-only, the RTX 3050 "
                        "trains ~226 samples/s there against ~68 at 704,256)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--prefetch", type=int, default=2, help="batches buffered ahead (rigload, SPDL)")
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.lidar and a.loader not in ("rigload", "torchvision"):
        p.error("--lidar: rigload and torchvision only")
    out_size = tuple(int(v) for v in a.out_size.split(","))
    cpus = [int(c) for c in a.cpus.split(",")] if a.cpus else None
    if cpus:
        psutil.Process().cpu_affinity(cpus)  # inherited by DataLoader worker processes
    bench.disable_power_throttling()

    # the loader factory reads these bench.py options
    cfg = argparse.Namespace(loader=a.loader, manifest=a.manifest, batch_size=a.batch_size,
                             seed=0, no_augment=False, out_size=out_size, lidar=a.lidar,
                             prefetch=a.prefetch, low_priority=True)
    dataset = (bench.make_dataset(a.loader, a.manifest, augment=True, seed=0, lidar=a.lidar,
                                  out_size=cfg.out_size)
               if a.loader in ("torchvision", "spdl") else None)
    loader = bench.make_loader(cfg, dataset, a.workers)

    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    # NCHW, not channels_last: on Windows, cuDNN 9.24's fp16 channels_last batch-norm kernels
    # made training 4.5x slower (73 % of GPU time); NCHW runs at the same speed on both OSes.
    model = DepthNet().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler()
    gpu = GpuMonitor()
    gpu.start()
    me = psutil.Process()

    def tree_cpu():
        total = 0.0
        for proc in [me, *me.children(recursive=True)]:
            try:
                t = proc.cpu_times()
                total += t.user + t.system
            except psutil.Error:
                pass
        return total

    batches = (b for _ in iter(int, 1) for b in loader)  # epochs back to back
    steps, waits, losses, peak = [], [], [], 0
    for step in range(a.warmup + a.steps):
        if step == a.warmup:
            torch.cuda.synchronize()
            gpu.active.set()
            cpu0, wall0 = tree_cpu(), time.perf_counter()
        t0 = time.perf_counter()
        batch = next(batches)
        t1 = time.perf_counter()
        img, target = to_gpu(batch, a.loader, a.lidar)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = model(img)
        valid = target > 0
        loss = F.l1_loss(pred.float()[valid], target[valid])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        if step >= a.warmup:
            steps.append(t2 - t0)
            waits.append(t1 - t0)
            losses.append(loss.item())
            peak = max(peak, sum(pr.memory_info().rss for pr in [me, *me.children(True)]))
    wall, cpu = time.perf_counter() - wall0, tree_cpu() - cpu0
    gpu.active.clear()
    gpu.halt.set()

    st = np.array(steps) * 1e3
    res = {
        "samples_per_s": a.steps * a.batch_size / wall,
        "step_ms_p50": float(np.percentile(st, 50)),
        "step_ms_p99": float(np.percentile(st, 99)),
        "data_wait_share": float(sum(waits) / sum(steps)),
        "gpu_util_mean": float(np.mean(gpu.samples)),
        "gpu_util_samples": len(gpu.samples),
        "cpu_percent": 100 * cpu / wall,
        "peak_rss_mb": peak / 2**20,
        "gpu_peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20,
        "loss_first_last": [losses[0], losses[-1]],
        # single batches are noisy: means over the first and last 20 timed steps
        "loss_mean_first20_last20": [float(np.mean(losses[:20])), float(np.mean(losses[-20:]))],
    }
    report = {"env": {**bench.environment(), "gpu": torch.cuda.get_device_name(0),
                      "cpus": cpus or "all"},
              "config": {**vars(a), "model": "ResNet-18 + U-Net decoder (Monodepth2 layout)",
                         "precision": "fp16 autocast", "output_size": list(out_size)},
              "results": res}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{a.loader} {a.out_size} workers={a.workers} cpus={a.cpus or 'all'} lidar={a.lidar}: "
          f"{res['samples_per_s']:.0f} samples/s, step p50 {res['step_ms_p50']:.0f} ms, "
          f"data wait {res['data_wait_share']:.0%}, GPU util {res['gpu_util_mean']:.0f} %, "
          f"loss (mean of 20 steps) {np.mean(losses[:20]):.2f} -> {np.mean(losses[-20:]):.2f}")
    del loader  # rigload / DataLoader shut down their workers here


if __name__ == "__main__":
    main()
