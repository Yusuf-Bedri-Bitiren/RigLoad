# Design

## Data path and every copy (Step 7, 2026-11-29)

From file to a normalized GPU tensor, per batch. "Copy" means the same bytes written again
somewhere else; decoding, resizing and projecting produce new data and are listed as work.

| # | Step | Copy? | Evidence |
|---|---|---|---|
| 1 | File → page cache → read buffer | Kernel read of the *encoded* bytes (JPEG/PNG, ~0.1 MB per sample; LiDAR `.bin` 1.7 MB) | OS; unavoidable without mmap |
| 2 | Decode RGB + depth | **No copy.** Without augmentation the decoders write straight into the sample's slot of the batch buffer (`decode_rgb_into`, `decode_depth_into`). With augmentation the crop + resize writes into the slot; flip and colour jitter work in place | `batch_buffers_hold_the_decoded_samples` (Rust); A/B below |
| 2a | Grey or RGBA JPEG (not 8-bit RGB) | One copy after conversion to RGB | `decode_into_slot_matches_decode` |
| 3 | LiDAR points | **No copy.** Each `.bin` is read straight into its slice of the batch's points buffer (sized from file sizes first), then transformed in place | Step 11; `lidar_without_augmentation_matches_the_stored_sparse_depth` |
| 4 | Batch buffers → NumPy | **No copy.** `PyArray1::from_vec` takes ownership of the Rust `Vec`; `reshape` to (B, H, W, C) is a view | `test_numpy_arrays_are_rusts_buffers`: no array owns its data, the owner is rust-numpy's `PySliceContainer` |
| 5 | NumPy → torch | **No copy.** `rigload.to_torch` uses `torch.from_numpy` | `test_to_torch_shares_memory`: same data pointer, writes visible both ways |
| 6 | `pin_memory=True` (optional, off by default) | One copy into page-locked memory | `test_pinned_copy_and_gpu_normalize` |
| 7 | Host → GPU | DMA transfer (unavoidable). From pageable memory the driver adds its own staging copy | below |
| 8 | Normalize | On the GPU: `permute` (a view; the result is channels_last) + `float` + scale | below |

Between file and GPU, rigload makes **no copies of its own** for 8-bit RGB input. The two
remaining copies are optional (pinning) or the driver's (pageable transfer).

### Measurements

All on the same laptop (i5-12500H, RTX 3050 Laptop, PCIe), plugged in.

**Decode straight into the slot vs. decode + copy** (`bench/results/step7_decode_ab.log`;
no augmentation, 1242×375, batches of 32 with fresh buffers, 7 interleaved rounds so
background load hits both alike; the laptop was in use):

| threads | decode + copy | into slot | median ratio (every round faster) |
|---:|---:|---:|---:|
| 1 | 243 samples/s | 275 | 1.13× |
| 8 | 1050 | 1270 | 1.21× |

**Handoff per batch** (`bench/results/handoff.json`; augmented 640×192, batch 32, with LiDAR:
80.6 MB = RGB 11.8, depth 7.9, sparse depth 7.9, points 53.1; medians of 30 batches; laptop
in use, so only medians are meaningful):

| stage | median ms |
|---|---:|
| `to_torch` (from_numpy) | 0.06 |
| `pin_memory` copy | 19.1 |
| host → GPU from pinned | 7.9 |
| host → GPU from pageable | 15.2 |
| GPU permute + float + normalize (RGB) | 2.1 |
| *not chosen:* CPU normalize to float32 NCHW | 49.8 |
| *not chosen:* pin + transfer that float32 RGB (4× the bytes of uint8) | 7.9 + 4.6 |

Clean bandwidth check with CUDA events, 53 MB (`bench/h2d_check.py`,
`bench/results/step7_h2d_check.log`): pinned 12.6 GB/s, pageable 8.5 GB/s.

### Decisions this supports

- **uint8 NHWC out, normalize on the GPU:** ~2 ms on the GPU vs. ~50 ms of CPU per batch, and
  4× fewer bytes to move.
- **Pinning stays off by default.** Pinning in the calling thread costs more than it saves:
  pin + pinned transfer ≈ 27 ms vs. a pageable transfer ≈ 15 ms. DataLoader avoids this by
  pinning in a background thread; for rigload the better route is buffers that are *born*
  pinned (Rust allocating page-locked memory), deferred to the Step 9 ablation.
- **DLPack deferred** (Step 12): NumPy already speaks DLPack, so JAX/CuPy can take the arrays.
