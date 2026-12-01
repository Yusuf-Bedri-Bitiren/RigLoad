"""The whole Step 9 benchmark suite in one command. Each run writes bench/results/<name>.json
(or .log); runs whose output already exists are skipped, so an interrupted suite resumes
where it stopped. --force reruns everything, --only picks runs by name prefix.

Needs: the synthetic bench set (tools/gen_synthetic.py) and nuScenes mini with its manifest
(docs/DATA.md); `maturin develop --release`; laptop plugged in and otherwise idle.
Takes several hours. Then: python bench/plots.py

On Linux (WSL2) it runs the Linux set instead: every loader on the camera path, including DALI
and dataio-rs (Linux-only wheels), plus rigload and torchvision with LiDAR.

Usage: python bench/run_suite.py [--list] [--only PREFIX ...] [--force]
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench" / "results"
NUS = str(ROOT / "data" / "nuscenes" / "manifest.jsonl")
SYN = str(ROOT / "data" / "synthetic" / "manifest.jsonl")
PY = sys.executable
COMMON = ["--repeats", "5", "--batches", "60"]
NUS_AUG = ["--manifest", NUS, "--lidar", "--out-size", "704,256", *COMMON]


def bench(*args: str) -> list[str]:
    return [PY, str(ROOT / "bench" / "bench.py"), *args]


RUNS: dict[str, list[str]] = {
    # nuScenes mini, augmentation + LiDAR, 704x256: the headline comparison
    "rigload_nuscenes_aug_lidar": bench("--loader", "rigload", "--workers", "1,2,4,8,12,16",
                                        *NUS_AUG),
    "torchvision_nuscenes_aug_lidar": bench("--loader", "torchvision", "--workers", "0,2,4,6",
                                            *NUS_AUG),
    "spdl_nuscenes_aug_lidar": bench("--loader", "spdl", "--workers", "1,2,4,8,12,16",
                                     *NUS_AUG),
    # prefetch depth (rigload, 8 threads)
    **{f"rigload_nuscenes_prefetch{p}": bench("--loader", "rigload", "--workers", "8",
                                               "--prefetch", str(p), *NUS_AUG)
       for p in (1, 4, 8)},
    # batch size (rigload 8 threads; torchvision 4 workers, its largest that fits in RAM)
    **{f"{name}_nuscenes_bs{bs}": bench("--loader", name, "--workers", w,
                                         "--batch-size", str(bs), *NUS_AUG)
       for bs in (16, 64) for name, w in (("rigload", "8"), ("torchvision", "4"))},
    # output size
    **{f"{name}_nuscenes_out{s.replace(',', 'x')}": [
        *bench("--loader", name, "--workers", w, *NUS_AUG), "--out-size", s]
       for s in ("352,128", "1408,512") for name, w in (("rigload", "8"), ("torchvision", "4"))},
    # synthetic, no augmentation: the official re-run of Step 5 (990) and torchvision's ~745
    "rigload_synthetic_noaug": bench("--loader", "rigload", "--manifest", SYN, "--no-augment",
                                     "--workers", "1,2,4,8,12,16", *COMMON),
    "torchvision_synthetic_noaug": bench("--loader", "torchvision", "--manifest", SYN,
                                         "--no-augment", "--workers", "0,2,4,6,8", *COMMON),
    # single-threaded per-stage costs
    "decode_nuscenes": [PY, str(ROOT / "bench" / "decode_compare.py"), "--manifest", NUS],
    "sample_cost_torchvision_nuscenes": [PY, str(ROOT / "bench" / "sample_cost.py"),
                                         "--manifest", NUS, "--out-size", "704,256"],
    "sample_cost_torchvision_synthetic": [PY, str(ROOT / "bench" / "sample_cost.py"),
                                          "--manifest", SYN, "--out-size", "640,192"],
    "stage_profile_nuscenes": ["cargo", "run", "--release", "-q", "-p", "rigload-core",
                               "--example", "stage_profile", "--", NUS, "300", "704,256"],
    "stage_profile_synthetic": ["cargo", "run", "--release", "-q", "-p", "rigload-core",
                                "--example", "stage_profile", "--", SYN, "300", "640,192"],
}
NUS_CAM = ["--manifest", NUS, "--out-size", "704,256", *COMMON]  # camera path, no LiDAR
# WSL2 (Ubuntu 24.04) on the same laptop: DALI and dataio-rs ship Linux wheels only, so every
# loader is re-run there and compared only with Linux numbers.
LINUX_RUNS: dict[str, list[str]] = {
    "rigload_nuscenes_cam_linux": bench("--loader", "rigload", "--workers", "1,2,4,8,12,16",
                                        *NUS_CAM),
    "torchvision_nuscenes_cam_linux": bench("--loader", "torchvision", "--workers", "0,2,4,6,8",
                                            *NUS_CAM),
    "spdl_nuscenes_cam_linux": bench("--loader", "spdl", "--workers", "1,2,4,8,16", *NUS_CAM),
    "dali_nuscenes_cam_linux": bench("--loader", "dali", "--workers", "1,2,4,8,12,16", *NUS_CAM),
    # dataio's pool size is fixed at import: one process per thread count
    **{f"dataio_nuscenes_cam_linux_t{t}": bench("--loader", "dataio", "--workers", str(t),
                                                 *NUS_CAM) for t in (1, 2, 4, 8, 12, 16)},
    "rigload_nuscenes_aug_lidar_linux": bench("--loader", "rigload", "--workers",
                                              "1,2,4,8,12,16", *NUS_AUG),
    "torchvision_nuscenes_aug_lidar_linux": bench("--loader", "torchvision", "--workers",
                                                  "0,2,4,6,8", *NUS_AUG),
}
if sys.platform == "linux":
    RUNS = LINUX_RUNS
LOG_ONLY = {"stage_profile_nuscenes", "stage_profile_synthetic"}  # print a table, no JSON


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--list", action="store_true")
    p.add_argument("--only", nargs="*", default=[])
    p.add_argument("--force", action="store_true")
    a = p.parse_args()

    for name, cmd in RUNS.items():
        if a.only and not any(name.startswith(o) for o in a.only):
            continue
        out = RESULTS / f"{name}.{'log' if name in LOG_ONLY else 'json'}"
        if a.list:
            print(f"{'done ' if out.exists() else 'todo '} {name}")
            continue
        if out.exists() and not a.force:
            print(f"skip {name} (exists)", flush=True)
            continue
        print(f"run  {name}", flush=True)
        log = RESULTS / f"suite_{name}.log"
        full = cmd if name in LOG_ONLY else [*cmd, "--out", str(out)]
        with open(log if name not in LOG_ONLY else out, "w", encoding="utf-8") as f:
            r = subprocess.run(full, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if r.returncode:
            sys.exit(f"{name} failed (exit {r.returncode}), see {log}")


if __name__ == "__main__":
    main()
