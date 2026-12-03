# rigload

A Rust-core Python data loader for multi-sensor training data (RGB, 16-bit depth, LiDAR), with
augmentations that keep every modality **and the calibration** consistent: camera intrinsics K
follows every crop, resize and flip, and the camera↔LiDAR extrinsic follows the point cloud's
flip, yaw and scale.

- **Rust core + PyO3:** decode, augmentation and batching run on native threads with the GIL
  released; batches reach NumPy / PyTorch without copies.
- **One random draw per sample**, shared by RGB, depth, K and the point cloud; depth is resized
  nearest-exact (never averaged with invalid zeros); LiDAR points get the image's flip plus yaw
  and scale, and sparse depth is re-projected from them.
- **Verified:** 10,000-case property tests (projecting with the updated K / extrinsic lands where
  the pixel operations moved each point); on nuScenes, the LiDAR→camera chain matches the
  official devkit to 5e-10 px over 216,415 points.

## Install

```bash
pip install rigload
```

Wheels for Linux (x86_64, aarch64), macOS (arm64, x86_64) and Windows (x86_64), CPython 3.11+.
Only NumPy is required; PyTorch is optional (`to_torch`). Status: 0.1.0, alpha
([CHANGELOG](https://github.com/Yusuf-Bedri-Bitiren/RigLoad/blob/main/CHANGELOG.md), [API reference](https://github.com/Yusuf-Bedri-Bitiren/RigLoad/blob/main/docs/API.md)).

## Quickstart

A manifest is a JSON Lines file, one sample per line (paths relative to it):

```json
{"id": "000001", "rgb": "rgb/000001.jpg", "depth": "depth/000001.png", "width": 1600, "height": 900,
 "K": [[1266.4, 0, 816.3], [0, 1266.4, 491.5], [0, 0, 1]], "depth_scale": 256.0,
 "lidar": "lidar/000001.bin", "lidar_dims": 5, "T_cam_lidar": [[...4x4...]]}
```

(one line per sample in the real file; `tools/nuscenes_manifest.py` builds one for nuScenes).

```python
import rigload
import torch

loader = rigload.Loader("manifest.jsonl", batch_size=16, num_threads=6, seed=0,
                        augment=True, out_size=(704, 256), lidar=True)
for epoch in range(10):
    for batch in loader:                       # each iter() is a new, reshuffled epoch
        t = rigload.to_torch(batch)            # zero-copy: rgb (B,H,W,3) uint8, depth, K, points...
        x = t["rgb"].cuda(non_blocking=True).permute(0, 3, 1, 2).float().contiguous()
        depth_m = t["depth"].cuda().int().float() / t["depth_scale"].cuda().float().view(-1, 1, 1)
        # K, points, point_offsets and T_cam_lidar match the augmented image
        ...
```

Training tip: give rigload fewer threads than cores (it leaves the training loop a CPU; see
[docs/API.md](https://github.com/Yusuf-Bedri-Bitiren/RigLoad/blob/main/docs/API.md)).

## Benchmarks

One laptop: Intel i5-12500H (12 cores / 16 threads), 15.7 GiB RAM, RTX 3050 Laptop 4 GB;
Windows 11, and Ubuntu 24.04 under WSL2 for the Linux-only baselines. Batch 32, warm page
cache, median of 5 repeats, samples/s (peak RSS). Every number, the method and the caveats are
in [bench/results/README.md](https://github.com/Yusuf-Bedri-Bitiren/RigLoad/blob/main/bench/results/README.md).

**nuScenes mini, augmentation + LiDAR, 704×256 (Windows)**

| workers / threads | PyTorch DataLoader + torchvision | Meta SPDL (threads) | rigload |
|---:|---:|---:|---:|
| 2 | 96 | 78 | 210 |
| 4 | 163 (3.77 GB) | 138 (0.86 GB) | **360 (0.62 GB)** |
| 8 | stopped at 6 workers: out of RAM | 144 | 486 |
| 16 | | 117 | 581 (0.74 GB) |

**nuScenes mini, camera path only, 704×256 (Linux / WSL2)**: DALI and dataio-rs have no
point-cloud support, so this comparison leaves LiDAR out.

| threads | NVIDIA DALI (GPU decode) | dataio-rs (RGB only) | rigload (RGB + depth) |
|---:|---:|---:|---:|
| 4 | **519** (0.94 GB) | 324 (0.77 GB) | 371 (0.45 GB) |
| 8 | **626** | 426 | 488 |
| 16 | **627** (1.65 GB) | 559 (0.97 GB) | 566 (0.83 GB) |

- **DALI is faster on the camera path** (1.1–1.4×): it decodes and resizes on the GPU, the same
  GPU a training job would use.
- rigload leads dataio-rs up to 8 threads and ties it at 16 while also handling 16-bit depth,
  which dataio-rs can't decode.
- With LiDAR, rigload is 2.2× the PyTorch DataLoader at equal parallelism with 6× less memory;
  its LiDAR path is 5.5× faster per sample than the NumPy version.

- **In training** (ResNet-18 depth U-Net on the RTX 3050): at full size the GPU is the limit for
  every loader; at 352×128, standing in for a faster GPU, rigload keeps the GPU busiest on 4 cores
  (203 samples/s vs 190 torchvision, 163 DALI, which shares the GPU), while torchvision leads
  with all 16 threads (195 vs 184). Worker threads run below normal priority by default so the
  training loop always gets a CPU.

![throughput, nuScenes + LiDAR](https://raw.githubusercontent.com/Yusuf-Bedri-Bitiren/RigLoad/main/bench/plots/nuscenes_throughput.png)

**Reproduce:** get the data ([docs/DATA.md](https://github.com/Yusuf-Bedri-Bitiren/RigLoad/blob/main/docs/DATA.md)), build in release mode, then

```powershell
python bench/run_suite.py   # every run; skips finished ones, resumes after interruption
python bench/plots.py
```

On Linux the same command runs the DALI / dataio-rs set (`pip install -e ".[bench-linux]"`).

## Development

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install maturin
.\.venv\Scripts\maturin.exe develop --release --extras test
.\.venv\Scripts\python.exe -m pytest
cargo test
```

Optional libjpeg-turbo JPEG decode (1.14–1.18× in the loader on Windows, less on Linux; needs
cmake, NASM and ninja): `maturin develop --release --features turbojpeg`.

Synthetic RGB-D + LiDAR data (seeded; a 20-sample set is committed in `tests/fixtures/synthetic/`):

```powershell
.\.venv\Scripts\python.exe tools\gen_synthetic.py --out data\synthetic --n 1000 --seed 0
```

Design notes: [docs/DESIGN.md](https://github.com/Yusuf-Bedri-Bitiren/RigLoad/blob/main/docs/DESIGN.md); decisions: [docs/DECISIONS.md](https://github.com/Yusuf-Bedri-Bitiren/RigLoad/blob/main/docs/DECISIONS.md);
prior art: [docs/PRIOR_ART.md](https://github.com/Yusuf-Bedri-Bitiren/RigLoad/blob/main/docs/PRIOR_ART.md); environment: [docs/SETUP.md](https://github.com/Yusuf-Bedri-Bitiren/RigLoad/blob/main/docs/SETUP.md).

## License

Licensed under either of [Apache License 2.0](https://github.com/Yusuf-Bedri-Bitiren/RigLoad/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/Yusuf-Bedri-Bitiren/RigLoad/blob/main/LICENSE-MIT), at your option.
