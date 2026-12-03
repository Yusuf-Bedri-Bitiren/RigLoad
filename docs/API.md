# API reference (rigload 0.1.0)

```python
import rigload
```

Everything below is also in the type stubs (`python/rigload/_rigload.pyi`), which editors show
on hover.

## Manifest

A loader reads a JSON Lines file, one sample per line. Paths are relative to the manifest's
folder.

| field | required | meaning |
|---|---|---|
| `id` | yes | sample name, used in error messages and `batch["ids"]` |
| `rgb` | yes | JPEG or PNG; 8-bit RGB (grey and RGBA are converted) |
| `depth` | yes | 16-bit single-channel PNG; 0 = no measurement |
| `width`, `height` | yes | image size; every file is checked against it |
| `K` | yes | 3×3 camera intrinsics, pixel centres at integer coordinates |
| `depth_scale` | yes | stored depth value per metre (e.g. 256 for KITTI and nuScenes) |
| `lidar` | with `lidar=True` | point cloud, raw little-endian float32 rows (KITTI `.bin`, nuScenes `.pcd.bin`) |
| `lidar_dims` | no (default 4) | floats per point: 4 for KITTI (x, y, z, intensity), 5 for nuScenes (+ ring) |
| `T_cam_lidar` | with `lidar=True` | 4×4 transform from LiDAR to camera coordinates |
| `depth_sparse` | no | ignored by the loader; kept for tools |

`tools/nuscenes_manifest.py` builds one for nuScenes mini (see `docs/DATA.md`);
`tools/gen_synthetic.py` writes a synthetic dataset with its manifest.

## `rigload.Loader`

```python
Loader(manifest, batch_size=32, num_threads=None, prefetch=2, seed=0, shuffle=True,
       drop_last=False, augment=False, out_size=(640, 192), crop_scale=(0.8, 1.0),
       flip_prob=0.5, jitter=0.2, lidar=False, yaw_range=pi / 4, scale_range=(0.95, 1.05),
       low_priority=True)
```

Parallel, prefetching loader. `iter(loader)` starts the next epoch, shuffled from
`(seed, epoch)`; `len(loader)` is the number of batches per epoch. Every sample's random draw
comes from `(seed, epoch, index)`, so the output doesn't depend on thread scheduling.

| parameter | meaning |
|---|---|
| `num_threads` | worker threads; default: logical CPUs. **When training, use fewer threads than cores** (measured best: 2–3 on 4 cores, 4 on 16), so the training loop keeps a CPU. |
| `prefetch` | batches prepared ahead of the consumer |
| `augment` | random crop → resize to `out_size` (width, height) → horizontal flip → brightness / contrast / saturation jitter; K is updated, depth is resized nearest-exact and never jittered |
| `crop_scale` | crop height as a fraction of the largest crop with the output's aspect ratio |
| `lidar` | load points; with `augment` they get the image's flip (as a mirror), a yaw in `[-yaw_range, yaw_range]` about the LiDAR z axis and a scale from `scale_range` about the camera centre; `T_cam_lidar` and `depth_scale` are updated so everything still projects consistently |
| `low_priority` | worker threads below normal priority, so the training thread always gets a CPU first (training on 4 cores: 149 → 181 samples/s). `False` only to benchmark the loader with nothing else running. |

Errors (unreadable or malformed files, size mismatches, missing LiDAR fields) raise Python
exceptions that name the file and sample.

### Batches

Each batch is a dict of NumPy arrays (moved from Rust, not copied):

| key | shape, dtype | notes |
|---|---|---|
| `rgb` | (B, H, W, 3) uint8 | NHWC |
| `depth` | (B, H, W) uint16 | metres = value / `depth_scale` |
| `K` | (B, 3, 3) float64 | intrinsics of the (augmented) image |
| `depth_scale` | (B,) float64 | changes with the LiDAR scale augmentation |
| `ids` | list of str | |
| `indices` | (B,) int64 | rows of the manifest |
| `depth_sparse` | (B, H, W) uint16 | `lidar=True`: the augmented points projected, nearest point wins |
| `points` | (N, D) float32 | `lidar=True`: all samples' points, x, y, z first |
| `point_offsets` | (B + 1,) int64 | sample j owns `points[point_offsets[j]:point_offsets[j + 1]]` |
| `T_cam_lidar` | (B, 4, 4) float64 | `lidar=True`: LiDAR → camera after augmentation |

Projecting `points` with `T_cam_lidar` and `K` lands on the augmented image, at the depth
`depth / depth_scale` holds there.

## `rigload.to_torch(batch, pin_memory=False)`

The batch's arrays as torch tensors sharing the same memory (no copy). `pin_memory=True` copies
each array into page-locked memory for `.to("cuda", non_blocking=True)`; measured, that costs
more than it saves on the reference laptop (`docs/DESIGN.md`). Normalize on the GPU:

```python
t = rigload.to_torch(batch)
x = t["rgb"].to("cuda", non_blocking=True).permute(0, 3, 1, 2).float()
x = x.contiguous()  # NCHW memory: cuDNN on Windows has a slow channels_last fp16 path
```

## Single files

| function | returns |
|---|---|
| `decode_rgb(path)` | (H, W, 3) uint8 |
| `decode_depth(path)` | (H, W) uint16; anything but a 16-bit grey PNG raises `ValueError` |
| `load_sample(manifest, index)` | `{"id", "rgb", "depth", "K", "depth_scale"}` of one manifest row |
| `augment_sample(rgb, depth, k, params, out_size)` | `{"rgb", "depth", "K"}` for explicit crop / flip / jitter parameters; for tests and comparisons |
| `__version__` | the installed version |

## Build options

The wheels on PyPI use a pure-Rust JPEG decoder. Building from source with
`maturin develop --release --features turbojpeg` decodes JPEGs with libjpeg-turbo instead
(1.14–1.18× in the loader on Windows, up to 1.09× on Linux); it needs cmake, NASM and ninja.
