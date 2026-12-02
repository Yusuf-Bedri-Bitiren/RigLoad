"""Plots for bench/results/README.md from the suite's JSON files (python bench/run_suite.py).

Writes bench/plots/nuscenes_throughput.png and bench/plots/nuscenes_memory.png:
nuScenes mini, augmentation + LiDAR, 704x256, median of 5 repeats, min-max as error bars.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, PLOTS = ROOT / "bench" / "results", ROOT / "bench" / "plots"
# validated categorical slots 1-3 (blue, orange, aqua); identity also carried by direct labels
LOADERS = {
    "rigload": ("rigload (Rust threads)", "#2a78d6", "o"),
    "torchvision": ("torchvision + DataLoader (processes)", "#eb6834", "s"),
    "spdl": ("SPDL (Python threads)", "#1baf7a", "^"),
    "dali": ("DALI (GPU, RGB + depth)", "#eda100", "D"),
    "dataio": ("dataio-rs (Rust, RGB only)", "#e87ba4", "v"),
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
WINDOWS = ("nuscenes_aug_lidar", ["rigload", "torchvision", "spdl"],
           "nuScenes mini, augmentation + LiDAR, 704x256, batch 32; i5-12500H, 15.7 GiB, "
           "Windows 11. torchvision stops at 6 workers: RAM.")
LINUX = ("nuscenes_cam_linux", list(LOADERS),
         "nuScenes mini, camera path (no LiDAR), 704x256, batch 32; same laptop under WSL2 "
         "(Ubuntu 24.04, 12 GB); DALI uses the RTX 3050.")


def series(loader: str, metric: str, suffix: str):
    # dataio runs one thread count per process: its results are split over _t<N> files
    files = [RESULTS / f"{loader}_{suffix}.json"]
    if not files[0].exists():
        files = sorted(RESULTS.glob(f"{loader}_{suffix}_t*.json"))
    data = [r for f in files for r in json.loads(f.read_text())["results"]]
    data.sort(key=lambda r: r["workers"])
    rows = [r for r in data if "median" in r]  # entries stopped on low RAM have no numbers
    return ([r["workers"] for r in rows], [r["median"][metric] for r in rows],
            [r["min"][metric] for r in rows], [r["max"][metric] for r in rows])


def plot(setup, metric: str, ylabel: str, title: str, out: str) -> None:
    suffix, loaders, note = setup
    fig, ax = plt.subplots(figsize=(7.5, 4.2 if len(loaders) <= 3 else 4.8), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ends = []
    for loader in loaders:
        label, color, marker = LOADERS[loader]
        x, med, lo, hi = series(loader, metric, suffix)
        ax.errorbar(x, med, yerr=[[m - a for m, a in zip(med, lo)], [b - m for m, b in zip(med, hi)]],
                    color=color, marker=marker, markersize=6, linewidth=2, capsize=0,
                    markeredgecolor="#fcfcfb", markeredgewidth=1.5, label=label)
        ends.append([med[-1], x[-1], label.split(" (")[0]])
    # direct labels at line ends, pushed apart vertically so close ends don't overlap
    gap = 0.05 * max(e[0] for e in ends)
    ends.sort()
    for below, e in zip(ends, ends[1:]):
        e[0] = max(e[0], below[0] + gap)
    for y, x_end, name in ends:
        ax.annotate(name, (x_end, y), xytext=(8, 0), textcoords="offset points", va="center",
                    color=INK, fontsize=9)
    ax.set_xlabel("worker processes / threads", color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.set_xticks([0, 1, 2, 4, 6, 8, 12, 16])
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)
    if len(loaders) > 3:  # five lines leave no free corner: legend under the axes
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, ncol=3, loc="upper center",
                  bbox_to_anchor=(0.5, -0.16))
    else:
        ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.text(0.01, 0.01, note, color=MUTED, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    PLOTS.mkdir(exist_ok=True)
    fig.savefig(PLOTS / out, facecolor=fig.get_facecolor())
    print(f"-> {PLOTS / out}")


TRAIN_ORDER = ["torchvision", "spdl", "dali", "rigload"]
# GPU-only ceilings, NCHW (step10_gpu_ceiling_*.log)
CEILING = {"704x256": {"": 68, "_linux": 68}, "352x128": {"": 227, "_linux": 230}}


def plot_training(size: str, out: str) -> None:
    """Step 10: samples/s and GPU utilization while training, per loader, all threads vs 4 cores,
    Windows and Linux side by side (same y scales)."""
    settings = [("all", "all threads", "#2a78d6"), ("4cpu", "4 cores", "#eb6834")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), dpi=150, sharey="row")
    fig.patch.set_facecolor("#fcfcfb")
    for col, (suffix, os_name) in enumerate((("", "Windows 11"), ("_linux", "Linux (WSL2)"))):
        names = [n for n in TRAIN_ORDER if (RESULTS / f"train_{n}_{size}_all{suffix}.json").exists()]
        for row, (metric, label) in enumerate((("samples_per_s", "samples/s"),
                                               ("gpu_util_mean", "GPU utilization, %"))):
            ax = axes[row][col]
            ax.set_facecolor("#fcfcfb")
            for k, (tag, set_label, color) in enumerate(settings):
                xs = [i + (k - 0.5) * 0.38 for i in range(len(names))]
                vals = [json.loads((RESULTS / f"train_{n}_{size}_{tag}{suffix}.json").read_text())
                        ["results"][metric] for n in names]
                bars = ax.bar(xs, vals, width=0.36, color=color, label=set_label,
                              edgecolor="#fcfcfb", linewidth=2)
                ax.bar_label(bars, fmt="%.0f", fontsize=7, color=MUTED, padding=2)
            if metric == "samples_per_s":
                ceil = CEILING[size][suffix]
                ax.axhline(ceil, color=MUTED, linewidth=1, linestyle="--")
                ax.text(len(names) - 0.5, ceil, f"GPU alone: {ceil}", ha="right", va="bottom",
                        fontsize=7, color=MUTED)
                ax.set_title(os_name, color=INK, loc="left", fontsize=10)
            ax.set_xticks(range(len(names)), [LOADERS[n][0].split(" ")[0] for n in names],
                          fontsize=8)
            ax.set_ylabel(label if col == 0 else "", color=MUTED)
            ax.set_ylim(0, 110 if metric == "gpu_util_mean" else CEILING[size][suffix] * 1.15)
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(GRID)
            ax.tick_params(colors=MUTED)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, labelcolor=INK, ncol=2,
               loc="upper center")
    fig.text(0.01, 0.035, f"Training a ResNet-18 depth U-Net, {size.replace('x', '×')}, batch 16, "
             "fp16, nuScenes mini; RTX 3050 Laptop, i5-12500H. One run each.", color=MUTED,
             fontsize=7)
    fig.text(0.01, 0.01, "All threads: all 16 logical CPUs; workers/threads rigload 16, SPDL and "
             "DALI 8, torchvision 4 (RAM). 4 cores: pinned to one logical CPU per P-core, "
             "4 workers/threads each.", color=MUTED, fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    PLOTS.mkdir(exist_ok=True)
    fig.savefig(PLOTS / out, facecolor=fig.get_facecolor())
    print(f"-> {PLOTS / out}")


if __name__ == "__main__":
    plot_training("352x128", "train_352x128.png")
    plot_training("704x256", "train_704x256.png")
    sps, rss = "samples/s (median, min-max bars)", "peak RSS, MB (all processes)"
    plot(WINDOWS, "samples_per_s", sps, "Throughput", "nuscenes_throughput.png")
    plot(WINDOWS, "peak_rss_mb", rss, "Memory", "nuscenes_memory.png")
    plot(LINUX, "samples_per_s", sps, "Throughput, camera path (WSL2)",
         "nuscenes_cam_linux_throughput.png")
    plot(LINUX, "peak_rss_mb", rss, "Memory, camera path (WSL2)", "nuscenes_cam_linux_memory.png")
