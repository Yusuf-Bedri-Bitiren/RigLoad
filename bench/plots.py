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
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def series(loader: str, metric: str):
    data = json.loads((RESULTS / f"{loader}_nuscenes_aug_lidar.json").read_text())["results"]
    rows = [r for r in data if "median" in r]  # entries stopped on low RAM have no numbers
    return ([r["workers"] for r in rows], [r["median"][metric] for r in rows],
            [r["min"][metric] for r in rows], [r["max"][metric] for r in rows])


def plot(metric: str, ylabel: str, title: str, out: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    for loader, (label, color, marker) in LOADERS.items():
        x, med, lo, hi = series(loader, metric)
        ax.errorbar(x, med, yerr=[[m - a for m, a in zip(med, lo)], [b - m for m, b in zip(med, hi)]],
                    color=color, marker=marker, markersize=6, linewidth=2, capsize=0,
                    markeredgecolor="#fcfcfb", markeredgewidth=1.5, label=label)
        ax.annotate(label.split(" (")[0], (x[-1], med[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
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
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.text(0.01, 0.01, "nuScenes mini, augmentation + LiDAR, 704x256, batch 32; i5-12500H, "
             "15.7 GiB, Windows 11. torchvision stops at 6 workers: RAM.", color=MUTED, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    PLOTS.mkdir(exist_ok=True)
    fig.savefig(PLOTS / out, facecolor=fig.get_facecolor())
    print(f"-> {PLOTS / out}")


if __name__ == "__main__":
    plot("samples_per_s", "samples/s (median, min-max bars)", "Throughput", "nuscenes_throughput.png")
    plot("peak_rss_mb", "peak RSS, MB (all processes)", "Memory", "nuscenes_memory.png")
