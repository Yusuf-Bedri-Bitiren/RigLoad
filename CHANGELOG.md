# Changelog

## 0.1.0 (2026-12)

First release.

- `rigload.Loader`: parallel, prefetching loader for RGB + 16-bit depth + optional LiDAR,
  described by a JSON Lines manifest; Rust core (rayon worker pool, bounded prefetch), GIL
  released while waiting, batches moved into NumPy without copies, `to_torch` without copies.
- Calibration-aware augmentation: crop, resize, flip and colour jitter with the intrinsics K
  updated; depth resized nearest-exact; LiDAR points mirrored, rotated (yaw) and scaled with
  `T_cam_lidar` and `depth_scale` kept consistent, sparse depth re-projected. Verified by
  10,000-case property tests and against the nuScenes devkit (5e-10 px).
- Determinism independent of thread scheduling: every random draw comes from
  `(seed, epoch, index)`.
- Worker threads below normal priority by default (`low_priority`), so a training loop on the
  same cores keeps its CPU.
- Optional `turbojpeg` build feature (libjpeg-turbo JPEG decode).
- Wheels: one abi3 wheel per platform for CPython ≥ 3.11 on Linux (x86_64, aarch64), macOS
  (arm64, x86_64) and Windows (x86_64).
- Benchmarks against PyTorch DataLoader + torchvision, Albumentations, Meta SPDL, NVIDIA DALI
  and dataio-rs, loader-only and in GPU training: `bench/results/README.md`.
