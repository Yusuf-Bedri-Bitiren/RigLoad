# Benchmark results

Every number here comes from the JSON files in this folder (2026-11-20, `bench/run_overnight.ps1`,
code at commit `af5d013`; the JSONs say `-dirty` only because the run's own new result files
were untracked).

**Machine:** Intel i5-12500H (4 P + 8 E cores, 16 threads), 15.7 GiB RAM, Windows 11,
plugged in, 6.7–7.3 GiB RAM available at start. Python 3.13.5, torch 2.14.1+cu130 (CPU only
here), torchvision 0.29.1, albumentationsx 2.6.6, OpenCV 5.1.
**Data:** synthetic bench set, 10,000 samples, 1242×375 RGB JPEG (q90, 4:4:4) + 16-bit depth
PNG, warm page cache.

## Decode, single-threaded (`decode.json`, Step 4)

300 files per kind, 5 passes, median ms per image (lower is better).

| file | rigload (Rust) | Pillow | torchvision.io | OpenCV | rigload vs fastest other |
|---|---:|---:|---:|---:|---:|
| RGB JPEG | 2.77 | 3.63 | **2.22** | 3.05 | 0.80× (slower) |
| depth PNG16, dense | **1.41** | 1.71 | 2.41 | 2.55 | 1.21× |
| depth PNG16, sparse | **0.52** | 0.97 | 1.78 | 1.83 | 1.85× |
| **RGB + dense depth** | **4.18** | 5.34 | 4.63 | 5.60 | 1.11× |

Criterion (pure Rust, fixtures): JPEG 2.81 ms, dense PNG16 1.47 ms, sparse 0.34 ms. The
Python-binding numbers match these, so the binding adds no measurable overhead.

## Baseline loaders: DataLoader `num_workers` sweep (Step 3)

Batch 32, 7 repeats × 200 timed batches, warm-up max(10, 2 × workers). samples/s is the median
(min–max). CPU %: 100 = one logical core. Peak RSS: summed over all processes (upper bound).

### With augmentation (crop → resize 640×192 → hflip → colour jitter, K updated)

**torchvision v2** (`torchvision_aug.json`)

| workers | samples/s | batch p50 ms | batch p99 ms | CPU % | peak RSS MB |
|---:|---:|---:|---:|---:|---:|
| 0 | 108 (100–109) | 294 | 349 | 1196 | 687 |
| 2 | 207 (206–208) | 154 | 305 | 212 | 1992 |
| 4 | 389 (386–391) | 39 | 300 | 414 | 3318 |
| 6 | 454 (431–458) | 3 | 402 | 619 | 4622 |
| 8 | 464 (437–477) | 3 | 548 | 817 | 5914 |

**Albumentations kernels** (`albumentations_aug.json`)

| workers | samples/s | batch p50 ms | batch p99 ms | CPU % | peak RSS MB |
|---:|---:|---:|---:|---:|---:|
| 0 | 76 (76–77) | 423 | 455 | 631 | 640 |
| 2 | 202 (195–204) | 159 | 318 | 212 | 1851 |
| 4 | 338 (313–361) | 25 | 386 | 414 | 3061 |
| 6 | 430 (428–445) | 3 | 438 | 614 | 4282 |
| 8 | **532 (509–536)** | 3 | 439 | 817 | 5505 |

### Without augmentation: decode + collate at full resolution (`torchvision_noaug.json`)

| workers | samples/s | batch p50 ms | batch p99 ms | CPU % | peak RSS MB |
|---:|---:|---:|---:|---:|---:|
| 0 | 119 (118–122) | 276 | 303 | 949 | 785 |
| 2 | 297 (267–300) | 109 | 233 | 221 | 2270 |
| 4 | 483 (453–502) | 14 | 284 | 436 | 3723 |
| 6 | 601 (562–647) | 8 | 312 | 646 | 5113 |
| 8 | see note: 6 of 7 repeats at **725–757**, then RAM < 1.5 GB | | | | |

**Note on 8 workers:** `overnight.log` shows 6 completed repeats (740, 757, 744, 740, 725, 754
samples/s) before the memory guard stopped the 7th. The harness then discarded them, a bug
fixed since: completed repeats are now kept and marked. Latency, CPU and RSS for this setting
were lost. A re-run on 2026-11-21 (`torchvision_noaug_w8.json`, `step5_torch_w8.log`) failed the
same way: RAM fell below 1.5 GB during warm-up, Windows reported "paging file too small"
(WinError 1455), and the Claude Code session running on the laptop crashed. So 8 workers
stays log-only on this machine; a full run needs the laptop with nothing else open.

## Step 5: rigload `Loader`, no augmentation (`rigload_noaug.json`, 2026-11-21)

Same data, batch size and protocol as above; `num_threads` rayon threads + 1 producer thread,
`prefetch=2`, `drop_last=True`. Code: Step 5 working tree on top of `af5d013`. Windows power
throttling disabled for the process (`power_throttling_disabled: true` in the JSON); 3.8 GiB
RAM available at start (rigload needs < 0.7 GB).

| threads | samples/s | batch p50 ms | batch p99 ms | CPU % | peak RSS MB |
|---:|---:|---:|---:|---:|---:|
| 1 | 185 (181–194) | 171 | 207 | 115 | 603 |
| 2 | 376 (372–384) | 84 | 103 | 212 | 609 |
| 4 | 691 (647–697) | 46 | 60 | 401 | 621 |
| 8 | 990 (961–998) | 32 | 46 | 740 | 638 |
| 12 | **1006 (943–1084)** | 31 | 54 | 1022 | 654 |
| 16 | 978 (927–1095) | 29 | 104 | 1139 | 697 |

**Comparison with the torchvision no-augmentation baseline:**

| | rigload, 8 threads | torchvision, 6 workers | torchvision, 8 workers |
|---|---:|---:|---:|
| samples/s | **990** | 601 | ~745 (log only) |
| rigload relative | — | **1.65×** | **1.33×** |
| CPU % | 740 | 646 | not measured |
| peak RSS | **0.64 GB** | 5.1 GB | > 5.1 GB |
| batch p99 ms | **46** | 312 | not measured |

**How we got here: the first run lost, profiling found why.** The first sweep
(`rigload_noaug_serial_collate.json`) peaked at 686 samples/s at 16 threads, 8% *below*
torchvision's ~745. Timing inside `load_batch` showed decode taking 19 ms per batch at
16 threads, and the copy into the batch buffer (`collate`) taking **25 ms on a single thread
at every thread count**. That copy is 75 MB per batch, most of the cost being first-touch page
faults on a fresh buffer. The fix: each worker copies its own sample into its slot of the
batch buffer, so the copy runs in parallel. Same machine, before → after:

| threads | 1 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|
| serial collate | 146 | 513 | 560 | 686 |
| parallel copy | 185 | 691 | 990 | 978 |

**Reading the numbers honestly:**

- **At equal parallelism (8), rigload is 1.33× torchvision's best**, using 8× less memory.
  The 8-worker torchvision number comes from the log of a run the memory guard stopped
  (6 of 7 repeats), so its CPU and latency are unknown.
- **It plateaus at about 1000 samples/s from 8 threads up.** The 12500H has 4 P-cores (8
  hyper-threads) and 8 slower E-cores, so threads 9–16 add little. 16 threads has a worse p99
  (104 ms) than 8 (46 ms).
- **Memory is where processes vs. threads shows most:** about 0.64 GB at every thread count,
  vs. ~0.65 GB per extra DataLoader worker.
- **Caveats:** no augmentation yet (Step 6 adds it; torchvision's augmented best is 464).
  The torchvision runs did not have the power-throttling opt-out, but they ran in a visible
  console window, which Windows does not throttle. Not re-verified.
- **A run we discarded:** a sweep launched without a visible window and without the opt-out
  got 94 samples/s at 1 thread, then jumped mid-run (580 → 1116 at 12 threads). Windows 11
  power throttling had moved it onto E-cores. `bench.py` now opts out on Windows for itself
  and its DataLoader workers.

## Step 6: rigload with augmentation (`rigload_aug.json`, 2026-11-22)

Same transforms and parameter ranges as the baselines: crop (scale 0.8–1) → resize to
640×192 (RGB antialiased bilinear, depth nearest-exact) → flip (p = 0.5) → brightness,
contrast, saturation ±0.2, K updated. Plugged in, power throttling disabled.

| threads | samples/s | batch p50 ms | batch p99 ms | CPU % | peak RSS MB |
|---:|---:|---:|---:|---:|---:|
| 1 | 145 (144–146) | 220 | 244 | 112 | 548 |
| 2 | 299 (298–299) | 107 | 114 | 211 | 554 |
| 4 | 564 (533–576) | 57 | 64 | 400 | 565 |
| 8 | 811 (801–827) | 40 | 51 | 743 | 577 |
| 12 | 977 (972–979) | 33 | 44 | 1024 | 590 |
| 16 | **1121 (1062–1142)** | 28 | 52 | 1380 | 605 |

**Comparison with the augmented baselines (all at their best setting, 8 workers):**

| | rigload, 8 threads | rigload, 16 threads | Albumentations, 8 workers | torchvision, 8 workers |
|---|---:|---:|---:|---:|
| samples/s | 811 | **1121** | 532 | 464 |
| vs Albumentations | 1.52× | **2.11×** | — | 0.87× |
| vs torchvision | 1.75× | **2.42×** | 1.15× | — |
| CPU % | 743 | 1380 | 817 | 817 |
| samples/s per 100 % CPU | **109** | 81 | 65 | 57 |
| peak RSS | **0.58 GB** | 0.61 GB | 5.5 GB | 5.9 GB |
| batch p99 ms | **51** | 52 | 439 | 548 |

**Reading the numbers honestly:**

- **At equal parallelism (8), rigload is 1.52× Albumentations and 1.75× torchvision**, with
  about 10× less memory and 1.7–1.9× the throughput per unit of CPU.
- **The 16-thread figure (2.11×) is not a like-for-like comparison:** the baselines could not
  run more than 8 workers on this laptop (memory), so it partly shows what threads allow on a
  memory-limited machine, not a faster kernel.
- **The gap is wider with augmentation than without** (1.33× → 1.52–1.75× at 8). The Python
  baselines pay per-sample interpreter and tensor overhead for every transform step; rigload
  runs them in one native pass per sample.
- **Augmented is faster than non-augmented at 16 threads** (1121 vs 978): the 640×192 output
  is 3.8× smaller than the full-resolution batch, so there is less to copy and hand over.
- **Correctness for these same parameters** (`tests/test_transforms.py`): K and depth are
  identical to the torchvision baseline; RGB differs by at most 4 levels (mean 0.095).
- A first run of this sweep on battery power (`rigload_aug_battery.json`, not used) gave
  similar numbers from 2 threads up, but 76–125 at 1 thread.

## Step 11: augmentation + LiDAR (2026-11-22)

Same augmentation as Step 6, plus per sample: read the KITTI `.bin` (~106k points, 1.7 MB),
flip/yaw/scale the points, update `T_cam_lidar`, re-project sparse depth with K′ and T′.
torchvision baseline: the same math in NumPy (`bench/common.py`), tested for the same
consistency (`tests/test_lidar.py`). `--samples 3000` (5.2 GB incl. LiDAR, warmed first, so it
stays in RAM), 100 timed batches × 7 repeats, plugged in, throttling off. Files:
`rigload_aug_lidar.json`, `torchvision_aug_lidar.json`.

| workers / threads | rigload samples/s | torchvision samples/s | rigload RSS | torchvision RSS |
|---:|---:|---:|---:|---:|
| 0 / 1 | **83** (78–86) | 31 (30–32) | 0.61 GB | 0.82 GB |
| 2 | **180** (166–195) | 65 (60–68) | 0.61 GB | 2.35 GB |
| 4 | **339** | stopped: RAM below 1.5 GB | 0.62 GB | – |
| 8 | **470** (438–515) | – | 0.64 GB | – |
| 16 | **581** (515–620) | – | 0.66 GB | – |

**Reading the numbers honestly:**

- **At equal parallelism, rigload is 2.7–2.8× torchvision** (1 vs 0, 2 vs 2), at 3.8× less
  memory and ~3.3× the throughput per unit of CPU (2 vs 2: 192 % vs 229 % CPU).
- **torchvision could not go past 2 workers in this run:** only 4.5 GB RAM was free at start
  (other apps open), and the memory guard stopped the 4-worker sweep. On a machine with more
  free RAM it would scale further, so **581 vs 65 (8.9×) is not a like-for-like speedup**;
  what it does show is that rigload's threads need ~0.6 GB where torchvision's processes
  need ~0.75 GB each.
- **LiDAR costs rigload 42–48 %** of its Step 6 camera-only throughput (470 vs 811 at 8
  threads, 581 vs 1121 at 16). Each sample's points are 1.7 MB, against ~0.1 MB for its RGB
  and depth files together.
- **Two fixes came out of this step's first run** (kept as `*_10k_unfused.json`,
  `*_10k_partial.json`): (1) the full 10k set is 16.5 GB, more than this laptop's RAM, so it
  measured the disk, and only rigload was fast enough to be held back; (2) points went through
  5 passes per sample (read, parse copy, transform, project, concat copy). Reading each `.bin`
  straight into its slice of the batch buffer removed two passes and all per-sample buffers.
  Together: 194 → 470 samples/s at 8 threads, 275 → 581 at 16.
- The NumPy projection was checked for a faster form (`np.minimum.at`): identical output, no
  faster, so the baseline is not handicapped by it.

## Step 8: real data (nuScenes mini), augmentation + LiDAR

All 2424 camera samples (404 keyframes × 6 cameras; 1600×900 JPEG, 5-value LiDAR points,
depth PNGs rendered from LiDAR), output 704×256, batch 32, 5 repeats × 60 batches, warm page
cache (0.7 GB of files), plugged in, power throttling off. Files:
`rigload_nuscenes_aug_lidar.json`, `torchvision_nuscenes_aug_lidar.json`, logs
`step8_bench_*.log`. Only 4 GB of RAM was free when the run started (other apps open).

| loader | workers / threads | samples/s median (min–max) | batch p99 ms | CPU % | peak RSS MB |
|---|---:|---:|---:|---:|---:|
| torchvision + NumPy | 0 | 44 (44–45) | 794 | 1193 | 779 |
| torchvision + NumPy | 2 | 96 (95–97) | 687 | 231 | 2270 |
| torchvision + NumPy | 4 | 163 (159–164) | 784 | 447 | 3771 |
| torchvision + NumPy | 6 | stopped: free RAM < 1.5 GB | | | |
| rigload | 1 | 79 (78–80) | 429 | 118 | 592 |
| rigload | 2 | 158 (149–159) | 218 | 217 | 597 |
| rigload | 4 | 292 (287–292) | 123 | 408 | 611 |
| rigload | 8 | 413 (407–416) | 86 | 756 | 622 |
| rigload | 12 | 469 (452–470) | 83 | 1066 | 660 |
| rigload | 16 | 479 (475–493) | 109 | 1371 | 677 |

- **At equal parallelism rigload is 1.65–1.79× torchvision** (158 vs 96 at 2, 292 vs 163 at 4)
  at about the same CPU %, with 6.2× less memory at 4 (0.61 vs 3.77 GB).
- **Best against best: 479 vs 163 samples/s (2.9×)**, but torchvision's best is capped by this
  laptop's RAM, not by its speed; with more free memory it would go further.
- **The gap is smaller than on synthetic data** (2.7–2.8× in Step 11). Step 9's per-stage
  profile found why (corrected; the first guess here blamed JPEG decode): the baseline got
  *faster*, not rigload slower. nuScenes has 34.7k points per sample against 103.5k
  synthetic, and the baseline's NumPy LiDAR path costs 3.9 ms instead of 11.0 ms per sample.
  See "Where a sample's time goes" under Step 9.
- `num_workers=0` again uses ~12 cores (1193 % CPU) for 44 samples/s.

## Step 9: full suite (`python bench/run_suite.py`, then `python bench/plots.py`)

Same laptop, plugged in, power throttling off, warm page cache, batch 32, 5 repeats × 60
batches unless stated. Only 4–5 GB of RAM was free when the suite started (other apps open),
which is what stops the process-based baseline early. Each run's JSON and log
(`suite_<name>.log`) are in this folder.

### nuScenes mini, augmentation + LiDAR, 704×256: three loaders

![throughput](../plots/nuscenes_throughput.png)
![memory](../plots/nuscenes_memory.png)

| workers / threads | torchvision + DataLoader | SPDL (threads) | rigload | rigload vs best other |
|---:|---:|---:|---:|---:|
| 0 / 1 | 44 (0 workers) | 32 | 113 | 2.6× |
| 2 | 96 | 78 | 210 | 2.19× |
| 4 | 163 (3.77 GB) | 138 (0.86 GB) | 360 (0.62 GB) | 2.21× |
| 8 | stopped at 6: RAM | 144 (0.95 GB) | 486 (0.66 GB) | 3.4× vs SPDL |
| 16 | | 117 (1.15 GB) | 581 (0.74 GB) | 5.0× vs SPDL |

rigload numbers are after per-thread buffer reuse (see "Linux scaling" below); the first suite
run, before it, gave 79 / 158 / 292 / 413 / 479 (in git history, commit `d92a313`).

- **SPDL** runs the torchvision baseline's exact per-sample Python (`bench/baseline_spdl.py`) on
  threads instead of processes. Memory drops 4.4× against DataLoader at 4, but throughput
  peaks at 144 (8 threads) and then falls, most likely because the Python parts of each
  sample hold the GIL (not profiled).
  SPDL's paper reports 74 % more ImageNet throughput than DataLoader; on this workload,
  this machine, threads alone were 0.85× DataLoader at 4. Our port may not be how SPDL's
  authors would write it (they also offer FFmpeg-based decoders, not used here so decode stays
  identical).
- **rigload scales to 12–16 threads** (P + E cores) because no stage holds the GIL.

### Where a sample's time goes (1 thread, before buffer reuse)

rigload: `cargo run --release -p rigload-core --example stage_profile` (`stage_profile_*.log`);
baseline: `bench/sample_cost.py` (`sample_cost_torchvision_*.json`).

| stage, mean ms | rigload nuScenes | rigload synthetic |
|---|---:|---:|
| decode RGB (JPEG) | 5.69 (46 %) | 3.68 (32 %) |
| decode depth (PNG16) | 1.47 (12 %) | 2.17 (19 %) |
| crop + resize + flip + jitter | 4.42 (36 %) | 3.54 (31 %) |
| read + transform + project points | 0.70 (6 %) | 1.99 (17 %) |
| **total** | **12.3** | **11.4** |

| per sample, ms | torchvision baseline | rigload | ratio |
|---|---:|---:|---:|
| nuScenes, camera only | 19.45 | 11.6 | 1.7× |
| nuScenes, LiDAR part (34.7k points) | 3.86 | 0.70 | 5.5× |
| synthetic, camera only | 10.02 | 9.4 | 1.07× |
| synthetic, LiDAR part (103.5k points) | 10.96 | 1.99 | 5.5× |

(rigload's camera-only figure is its total minus the point stages.) The LiDAR path is 5.5×
faster on both datasets; how much that shows in the total depends on the points per sample.
JPEG decode is the largest rigload stage; per image, libjpeg-turbo (torchvision.io) takes
5.16 ms against rigload's 6.69 (`decode_nuscenes.json`), the motivation for the optional
`turbojpeg` feature.

### Knobs (rigload 8 threads; torchvision 4 workers, the most that fit)

| setting | rigload | torchvision | note |
|---|---:|---:|---|
| prefetch 1 / 2 / 4 / 8 batches | 468 / 486 / 470 / 462 | — | within spread (prefetch 2 is the headline run, a different run). The benchmark's consumer does no work, so the producer is always the bottleneck; prefetch should only matter when the training step's time varies (Step 10) |
| batch 16 / 32 / 64 | 443 / 486 / 479 | 163 / 163 / 147 | rigload gains 10 % from 16 to 32, nothing more at 64; torchvision's p99 grows to 1.7 s at 64 |
| output 352×128 / 704×256 / 1408×512 | 581 / 486 / 248 | 242 / 163 / stopped: RAM | larger outputs cost both loaders more (resize, copies); rigload's lead is 2.4× at the smallest size, 3.0× at 704×256 (8 threads vs 4 workers, not equal parallelism) |

(rigload knob runs after buffer reuse; before: prefetch 413–420, batch 389 / 413 / 441, output
525 / 413 / 232.)

### Synthetic, no augmentation (re-run of Steps 3 and 5)

| workers / threads | torchvision | rigload | ratio |
|---:|---:|---:|---:|
| 0 / 1 | 160 | 281 | 1.76× |
| 2 | 355 | 576 | 1.62× |
| 4 | 608 (3.73 GB) | 983 (0.63 GB) | 1.62× |
| 8 | stopped at 6: RAM | 1420 | |
| 16 | | 1824 | |

- rigload at 8 threads: 990 in Step 5, 1420 now. Step 7's decode-into-slot accounts for 1.21×
  in its interleaved A/B; the rest is not attributed (different day, different free RAM).
- torchvision's ~745 at 8 workers (Step 3, log only) still can't be re-measured: 6 workers
  already ran out of RAM with these apps open.

### Linux (WSL2): DALI and dataio-rs

Same laptop, Ubuntu 24.04 under WSL2 (12 GB RAM limit, all 16 threads), Python 3.12, same
library versions as Windows except CPU-only torch; data copied into the Linux filesystem; 5
repeats × 60 batches; plugged in. Every loader was re-run here, so these numbers are compared
only with each other. Files: `*_linux*.json`, logs `suite_*_linux*.log`.
Reproduce: clone into WSL2, copy `data/` in, `maturin develop --release`,
`pip install "nvidia-dali-cuda130==2.4.0" "dataio-rs==0.5.9"`, then `python bench/run_suite.py`
(on Linux it runs this set).

**What each loader does per sample** (nuScenes, 704×256, augmentation, no LiDAR):

| loader | RGB | 16-bit depth | K update | where |
|---|---|---|---|---|
| rigload | ✓ | ✓ (nearest) | ✓ | CPU, Rust threads |
| torchvision + DataLoader, SPDL | ✓ | ✓ (nearest) | ✓ | CPU, Python processes / threads |
| DALI 2.4.0 | ✓ (decode + crop on the GPU) | ✓ (decoded on the CPU, resized on the GPU) | ✓ (in its Python source) | RTX 3050 + CPU threads |
| dataio-rs 0.5.9 | ✓ | ✗ (no 16-bit image mode) | ✓ (in its record factory) | CPU, Rust threads |

Each adapter (`bench/baseline_dali.py`, `bench/baseline_dataio.py`) takes the crop window and
flip from the same `draw_params` as the other baselines; checked against torchvision for the
same draws (image correlation ≥ 0.993, DALI's depth identical where both are valid).

![throughput, camera path, WSL2](../plots/nuscenes_cam_linux_throughput.png)
![memory, camera path, WSL2](../plots/nuscenes_cam_linux_memory.png)

| threads / workers | torchvision | SPDL | DALI (GPU) | dataio-rs (RGB only) | rigload |
|---:|---:|---:|---:|---:|---:|
| 0 / 1 | 90 (0 workers) | 77 | 140 | 108 | 119 |
| 2 | 159 | 129 | 330 | 192 | 219 |
| 4 | 207 (1.80 GB) | 151 (0.66 GB) | 519 (0.94 GB) | 324 (0.77 GB) | 371 (0.45 GB) |
| 8 | 202 (3.19 GB) | 142 | 626 (1.19 GB) | 426 (0.85 GB) | 488 (0.59 GB) |
| 12 | | | 647 | 511 | 526 |
| 16 | | 132 (1.05 GB) | 627 (1.65 GB) | 559 (0.97 GB) | 566 (0.83 GB) |

rigload after per-thread buffer reuse; its first run (`rigload_nuscenes_cam_linux_before_reuse.json`)
gave 112 / 209 / 326 / 393 / 401 / 413 and plateaued past 8 threads.

- **DALI is fastest on the camera path:** 1.40× rigload at 4 threads, 1.28× at 8, 1.11× at 16
  (519 / 626 / 627 vs 371 / 488 / 566), by decoding and resizing on the GPU. That GPU is the
  one a training job would use; Step 10 measures what that costs end to end.
- **rigload leads dataio-rs 1.10–1.15× up to 8 threads and ties it at 12–16** (566 vs 559),
  while also decoding and resizing depth, which dataio-rs can't.
- **rigload uses the least memory at every thread count** (0.45 GB at 4, 0.83 GB at 16, against
  0.66–1.80 and 0.97–1.65 GB).
- **The Python baselines stay behind:** rigload is 1.79× torchvision and 2.5× SPDL at 4.

**Linux scaling: what the plateau was.** The first Linux run plateaued at ~400 samples/s past
8 threads. Changing only the allocator (8 / 16 threads, 3 repeats): glibc default 388 / 428
(2.8 M page faults), `MALLOC_ARENA_MAX=2` 422 / 421, big blocks kept off `mmap` 400 / 450
(0.2 M faults), jemalloc 376 / 487. So the allocation pattern mattered: every sample allocated
~7 MB of full-resolution decode buffers plus resize scratch and freed them again, getting fresh
zeroed pages each time. Fix: each worker thread keeps its decode buffers and its `Resizer`
(`thread_local!` in `pipeline.rs` / `transform.rs`). Interleaved A/B, old vs new build, 7
rounds, camera path (`step9_alloc_ab_linux.log`, `step9_alloc_ab_windows.log`; `bench/ab.py`):

| threads | Linux (WSL2) | Windows |
|---:|---:|---:|
| 1 | 1.045× | 1.18× |
| 8 | 1.22× | 1.18× |
| 16 | **1.44×** | 1.27× |

Cost: each thread keeps ~7 MB (16 threads: ~115 MB), visible in the RSS columns above.

**Camera + LiDAR (WSL2)**: DALI and dataio-rs have no point-cloud ops, so only these two:

| threads / workers | torchvision + NumPy | rigload | ratio |
|---:|---:|---:|---:|
| 0 / 1 | 64 | 110 | 1.72× |
| 2 | 112 | 209 | 1.87× |
| 4 | 152 (2.23 GB) | 335 (0.57 GB) | 2.20× |
| 8 | 133 (3.94 GB) | 424 (0.78 GB) | 3.2× |
| 12 / 16 | | 432 / 463 | |

torchvision peaks at 4 workers here and slows at 6–8 (133). Best against best: 463 vs 152
(3.0×). Spreads are wider than on Windows; treat the Linux medians as ±10 %.

### Optional libjpeg-turbo decode (`--features turbojpeg`)

JPEG decode is rigload's largest stage on nuScenes (46 %), and libjpeg-turbo decodes a
1600×900 JPEG in 5.16 ms against the pure-Rust decoder's 6.69 (`decode_nuscenes.json`). The
feature decodes JPEGs with libjpeg-turbo straight into the batch slot (per-thread decompressor
and file buffer); other formats stay with the `image` crate. Default builds don't change.

The first Windows build was *slower* than pure Rust: with the Visual Studio generator the
`cmake` crate overwrites CMake's Release flags and drops `/O2`, so libjpeg-turbo's C code ran
unoptimized. `.cargo/config.toml` now selects Ninja (keeps `/O2 /Ob2`) and links the C runtime
DLL (`.cargo/turbojpeg.cmake`). Building the feature needs cmake, NASM and ninja.

Interleaved A/B in the loader, camera path, nuScenes 704×256, 5 rounds:

| threads | Windows | Linux (WSL2) |
|---:|---:|---:|
| 1 | 1.175× | 1.07× |
| 8 | 1.16× | 1.09× |
| 16 | 1.14× | ~1.00× (0.84–1.10 per round) |

The Windows A/B ran on the Ninja build just before the C-runtime fix (same compiled code, a
different C runtime linked). The Linux A/B ran while the machine was noisy (single-thread
throughput ~25 % below other runs), so read it as "small gain, at most ~10 %".

### What each optimization contributed (from each step's own A/B)

| optimization | measured | where |
|---|---|---|
| batch copy inside the parallel workers | 560 → 990 samples/s, no aug, 8 threads | Step 5 |
| decode straight into batch slots | 1.13× (1 thread), 1.21× (8), no aug | Step 7, `step7_decode_ab.log` |
| `.bin` read straight into the batch buffer | 194 → 470 at 8 threads, *together with* fitting the data in RAM | Step 11 |
| per-thread decode buffers + `Resizer` | 1.18× / 1.27× (Windows, 8 / 16 threads), 1.22× / 1.44× (Linux) | Step 9, `step9_alloc_ab_*.log` |
| optional `turbojpeg` feature (libjpeg-turbo instead of the pure-Rust JPEG decoder) | Windows 1.175× / 1.16× / 1.14× at 1 / 8 / 16 threads; Linux 1.07× / 1.09× / ~1.00× (noisy: 0.84–1.10 per round at 16) | Step 9, `step9_turbojpeg_ab_*.log` |
| worker threads below normal priority (`low_priority=True`, the default) | training, 4 cores: 149 → 181 samples/s (Windows); all threads: 161 → 178 | Step 10, `train_rigload_352x128_*normalprio.json` |
| prefetch depth > 1 | none measurable | Step 9 |
| pinned host memory | net loss (≈27 vs ≈15 ms per batch) | Step 7, `handoff.json` |

## Step 10: training on the GPU (`bench/train.py`)

A ResNet-18 encoder with a Monodepth2-style U-Net decoder (random init) learns metric depth from
RGB, supervised by the LiDAR depth (masked L1); batch 16, fp16 autocast, AdamW; nuScenes mini;
RTX 3050 Laptop (4 GB). 30 warm-up steps, then 300 timed steps (150 at 704×256), one run per
setting. Metrics over the timed steps: samples/s, step time, share of each step spent waiting
for data, GPU utilization (pynvml every 50 ms), CPU %, peak RSS. Files: `train_*.json`
(`*_linux` under WSL2), GPU-only ceilings in `step10_gpu_ceiling_*.log` (`bench/gpu_ceiling.py`).

Settings: **all threads** (16 logical CPUs; workers / threads per loader as in Step 9:
rigload 16, SPDL and DALI 8, torchvision 4, the most that fit in RAM next to training) and
**4 cores** (process and its workers pinned to one logical CPU per P-core, 4 workers / threads
each; under WSL2 these are 4 virtual CPUs). Every loader feeds the same loop; DALI and
dataio-rs have no LiDAR, so the main comparison supervises with the stored LiDAR depth image.

**GPU-only ceiling** (no loader, random tensors): 68 samples/s at 704×256 and 227 / 230 at
352×128 (Windows / Linux). 352×128 stands in for a faster training GPU, where the loader has
to keep up.

![training, 352x128](../plots/train_352x128.png)

**352×128, samples/s (GPU utilization)**

| loader | Windows, all | Windows, 4 cores | Linux, all | Linux, 4 cores | RAM |
|---|---:|---:|---:|---:|---:|
| torchvision + DataLoader | 179 (78 %) | 179 (79 %) | **195** (86 %) | 190 (85 %) | 4.1–4.5 GB |
| SPDL | 144 (63 %) | 170 (75 %) | 103 (45 %) | 164 (72 %) | 2.1–2.4 GB |
| DALI (GPU) | — | — | 166 (78 %) | 163 (76 %) | 2.8 GB |
| rigload | 178 (78 %) | **181** (79 %) | 184 (82 %) | **203** (90 %) | 2.0–2.3 GB |
| + LiDAR: torchvision | 174 | 169 | 177 | 173 | 4.2–4.7 GB |
| + LiDAR: rigload | 175 | **183** | 189 | **202** | 2.1–2.4 GB |

**704×256** is GPU-bound for every loader: 60–64 samples/s, GPU 80–96 % busy (DALI 61,
SPDL 52–61, torchvision 59–63, rigload 61–64; LiDAR included). On this GPU at full output
size the loader choice changes RAM, not speed.

- **With 4 cores, rigload keeps the GPU busiest:** 203 samples/s on Linux, 1.07× torchvision,
  1.24× DALI and SPDL; with LiDAR 1.16× torchvision (202 vs 173). On Windows it ties
  torchvision on the camera path (181 vs 179) and leads with LiDAR (183 vs 169, 1.08×).
- **With all threads, torchvision leads on Linux** (195 vs 184): 16 rigload threads crowd the
  training thread. rigload at 4 threads gets 198, at 8 threads 194
  (`train_rigload_352x128_all_*threads_linux.json`). Rule of thumb: in training, give rigload
  fewer threads than cores (best measured: 2–3 threads on 4 cores, 4 on 16).
- **DALI is the fastest loader alone (Step 9: 626 samples/s) but not in training here:** its
  decode and resize run on the same 4 GB GPU as the model, which then trains slower
  (163–166 samples/s, GPU 76–78 % busy with ~4 % data wait). On a bigger GPU this cost
  shrinks; on a small one it decides.
- **SPDL with 8 threads loses on Linux** (103 samples/s, GPU 45 % busy): its Python threads and
  the training loop share one GIL. Pinned to 4 cores it recovers to 164.
- **Memory:** rigload, SPDL and DALI need 2.0–2.8 GB in total; torchvision 4.1–4.7 GB (four
  worker processes, each with torch).

**Three pitfalls found on the way, each now handled in `train.py`:**
1. **cuDNN on Windows:** with `channels_last` + fp16, cuDNN 9.24's batch-norm kernels took 73 %
   of GPU time and made training 4.5× slower than on Linux (22 vs 79 samples/s at 704×256).
   Training runs in NCHW (same speed on both OSes); NHWC batches (rigload, DALI) are made
   contiguous NCHW on the GPU first, or they hit the slow path again.
2. **Worker priority:** 4 rigload threads on 4 cores starved the training thread (step time
   76 → 102 ms, 17 % data wait, 149 samples/s). Below-normal priority for the workers fixed it
   (181); it is now the Loader default (`low_priority=True`). It costs the loader *alone* up
   to 8 % at 16 threads (`step10_priority_ab_windows.log`), so `bench.py`, which has no
   consumer, passes `low_priority=False`.
3. **DALI hand-off:** DALI writes on its own CUDA stream and recycles its output buffers; the
   adapter waits for it and copies, as DALI's PyTorch iterator does.

DALI's loss ends a little higher than SPDL's on the same samples (6.30 vs 5.95, means of the
last 20 of 600 steps; `step10_loss_check_*_linux.json`): its colour jitter is computed differently. Speed is the measure here,
not accuracy.

## Numbers to beat

| setting | best baseline | at | cost |
|---|---|---|---|
| with augmentation | **532 samples/s** (Albumentations) | 8 workers | 817 % CPU, 5.5 GB RSS |
| with augmentation, torchvision | 464 samples/s | 8 workers | 817 % CPU, 5.9 GB RSS |
| no augmentation | **~745 samples/s** (median of 6 repeats, log only; re-run pending) | 8 workers | near this laptop's RAM limit |
| no augmentation, full metrics | 601 samples/s | 6 workers | 646 % CPU, 5.1 GB RSS |
| *rigload (Step 5), no augmentation* | *990 samples/s* | *8 threads* | *740 % CPU, 0.64 GB RSS* |
| *rigload (Step 6), with augmentation* | *811 / 1121 samples/s* | *8 / 16 threads* | *743 / 1380 % CPU, 0.58 / 0.61 GB RSS* |
| nuScenes, augmentation + LiDAR, SPDL threads | 144 samples/s | 8 threads | 502 % CPU, 0.95 GB RSS |
| no augmentation, torchvision (Step 9 re-run) | 608 samples/s | 4 workers (6 stopped: RAM) | 445 % CPU, 3.73 GB RSS |
| *rigload (Step 9), no augmentation* | *983 / 1420 / 1824 samples/s* | *4 / 8 / 16 threads* | *0.63–0.68 GB RSS* |
| with augmentation + LiDAR, torchvision | 65 samples/s | 2 workers (4 stopped: RAM) | 229 % CPU, 2.35 GB RSS |
| *rigload (Step 11), augmentation + LiDAR* | *180 / 470 / 581 samples/s* | *2 / 8 / 16 threads* | *0.61–0.66 GB RSS* |
| nuScenes mini, augmentation + LiDAR, torchvision | 163 samples/s | 4 workers (6 stopped: RAM) | 447 % CPU, 3.77 GB RSS |
| *rigload (Step 8), nuScenes mini, augmentation + LiDAR* | *292 / 413 / 479 samples/s* | *4 / 8 / 16 threads* | *0.61–0.68 GB RSS* |
| *rigload (Step 9, buffer reuse), same setting* | *360 / 486 / 581 samples/s* | *4 / 8 / 16 threads* | *0.62–0.74 GB RSS* |
| nuScenes camera path, Linux: DALI (GPU) | 519 / 626 / 627 samples/s | 4 / 8 / 16 threads | 0.94–1.65 GB RSS + the GPU |
| nuScenes camera path, Linux: dataio-rs (RGB only) | 324 / 426 / 559 samples/s | 4 / 8 / 16 threads | 0.77–0.97 GB RSS |
| *rigload, same, Linux (RGB + depth)* | *371 / 488 / 566 samples/s* | *4 / 8 / 16 threads* | *0.45–0.83 GB RSS* |

## Reading notes

- **Memory grows ~650 MB per worker**, because each worker is a process that loads torch. On this
  15.7 GiB laptop that caps the sweep at 6–8 workers. 8 workers without augmentation reached the
  limit on its last repeat (full-resolution batches are ~75 MB each). An earlier 12-worker
  attempt froze the desktop.
- **`num_workers=0` uses 6–12 cores anyway** (631–1196 % CPU): torch's intra-op threads and
  OpenMP spin-waiting in the main process.
- **Batch p50 drops to 3 ms at 6–8 workers** because batches are prefetched. The consumer then
  mostly waits on the slowest worker, which shows up as p99 of 400–550 ms.
- Synthetic depth PNGs compress much better than real ones, so depth decode is cheaper here
  than on real data (Step 8 checks this).
- The Albumentations baseline calls the kernels directly (no `Compose` overhead), so it is if
  anything optimistic.
