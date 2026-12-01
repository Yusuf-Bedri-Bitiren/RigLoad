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


if __name__ == "__main__":
    sps, rss = "samples/s (median, min-max bars)", "peak RSS, MB (all processes)"
    plot(WINDOWS, "samples_per_s", sps, "Throughput", "nuscenes_throughput.png")
    plot(WINDOWS, "peak_rss_mb", rss, "Memory", "nuscenes_memory.png")
    plot(LINUX, "samples_per_s", sps, "Throughput, camera path (WSL2)",
         "nuscenes_cam_linux_throughput.png")
    plot(LINUX, "peak_rss_mb", rss, "Memory, camera path (WSL2)", "nuscenes_cam_linux_memory.png")
