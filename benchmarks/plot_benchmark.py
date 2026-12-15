#!/usr/bin/env python
"""Plot benchmark figures from benchmarks/results/summary.tsv."""
import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUMMARY = os.path.join(REPO, "benchmarks", "results", "summary.tsv")
OUT_DIR = os.path.join(REPO, "benchmarks", "figures")


def load_summary():
    with open(SUMMARY) as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    data = {}
    for r in rows:
        key = (r["tier"], r["tool"], int(r["threads"]))
        data[key] = {
            "median_sec": float(r["median_sec"]),
            "speedup": float(r["speedup_vs_1thread"]) if r["speedup_vs_1thread"] else None,
        }
    return data


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        path = os.path.join(OUT_DIR, "%s.%s" % (name, ext))
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        print("wrote", path)
    plt.close(fig)


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#9A9A9A")
    ax.tick_params(axis="x", length=0, labelsize=10, colors="#222222", pad=8)
    ax.tick_params(axis="y", length=0, labelsize=9, colors="#666666")
    ax.yaxis.grid(True, color="#E8E8E8", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def fmt_time(v):
    if v >= 100:
        return "%.0f" % v
    if v >= 10:
        return "%.1f" % v
    return "%.2f" % v


def plot_runtime(data):
    tiers = [
        ("tiny", "Tiny (100)"),
        ("medium", "Medium (10K)"),
        ("large", "Large (100K)"),
        ("huge", "Huge (1M)"),
    ]

    def sec(tier, tool, threads=1):
        return data.get((tier, tool, threads), {}).get("median_sec")

    tools = [
        ("FastOLGA", "#2F4BD8", [
            sec("tiny", "fastolga"),
            sec("medium", "fastolga"),
            sec("large", "fastolga"),
            sec("huge", "fastolga"),
        ], [1, 1, 1, 1]),
        ("OLGA-Numba", "#9AA7FF", [
            sec("tiny", "olga_numba"),
            sec("medium", "olga_numba"),
            sec("large", "olga_numba"),
            sec("huge", "olga_numba") if sec("huge", "olga_numba") is not None
            else sec("huge", "olga_numba_parallel"),
        ], [1, 1, 1, 1]),
        ("OLGA-Original", "#4EA89F", [
            sec("tiny", "olga_original"),
            sec("medium", "olga_original"),
            sec("large", "olga_original"),
            sec("huge", "olga_original"),
        ], [1, 1, 1, 1]),
        ("IGoR", "#E39A5B", [
            sec("tiny", "igor", 1),
            sec("medium", "igor", 32),
            sec("large", "igor", 32),
            sec("huge", "igor", 32),
        ], [1, 32, 32, 32]),
    ]
    x = np.arange(len(tiers), dtype=float)
    n = len(tools)
    width = 0.18
    fig, ax = plt.subplots(figsize=(13.0, 4.3))
    for i, (label, color, vals, threads) in enumerate(tools):
        pos = x + (i - (n - 1) / 2.0) * width
        heights = [v - 1.0 if v is not None else 0.0 for v in vals]
        bars = ax.bar(pos, heights, width=width * 0.9, bottom=1.0, label=label,
                      color=color, edgecolor="none", zorder=3)
        for b, v, nt in zip(bars, vals, threads):
            if v is None:
                continue
            ax.text(b.get_x() + b.get_width() / 2.0, v * 1.10,
                    "%s\n(%dT)" % (fmt_time(v), nt),
                    ha="center", va="bottom", fontsize=7.8, color="#222222",
                    linespacing=1.15, zorder=4)
    ax.set_yscale("log")
    ax.set_ylim(1.0, 2600.0)
    ax.set_yticks([1, 10, 100, 1000])
    ax.set_yticklabels(["1", "10", "100", "1000"])
    ax.set_ylabel("Wall-clock time (s, log scale)", fontsize=10, color="#444444")
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in tiers])
    style_axes(ax)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=4,
                    frameon=False, fontsize=9.5, handlelength=1.2, columnspacing=1.8)
    for text in leg.get_texts():
        text.set_color("#333333")
    fig.subplots_adjust(top=0.82)
    save(fig, "benchmark_runtime")


def plot_thread_runtime(data):
    groups = [
        ("FastOLGA\n1M", "huge", "fastolga"),
        ("OLGA-Numba\nprocess-sharded\n1M", "huge", "olga_numba_parallel"),
    ]
    threads = [1, 2, 4, 8, 16, 32]
    colors = ["#D7E0F8", "#B4C5EF", "#8FA7E4", "#6884D3", "#4461B8", "#243F8F"]
    x = np.arange(len(groups), dtype=float)
    n = len(threads)
    width = 0.13
    fig, ax = plt.subplots(figsize=(9.8, 4.3))
    for i, (t, color) in enumerate(zip(threads, colors)):
        pos = x + (i - (n - 1) / 2.0) * width
        vals = [data[(tier, tool, t)]["median_sec"] for _, tier, tool in groups]
        bars = ax.bar(pos, vals, width=width * 0.9, label="(%dT)" % t, color=color,
                      edgecolor="none", zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 2.0, "%.1f" % v,
                    ha="center", va="bottom", fontsize=7.8, color="#222222", zorder=4)
    ax.set_ylim(0.0, 195.0)
    ax.set_yticks([0, 50, 100, 150])
    ax.set_ylabel("Wall-clock time (s)", fontsize=10, color="#444444")
    ax.set_xticks(x)
    ax.set_xticklabels([label for label, _, _ in groups], fontsize=9.5, linespacing=1.3)
    style_axes(ax)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=6, title=None,
                    frameon=False, fontsize=9.5, handlelength=1.2, columnspacing=1.6)
    for text in leg.get_texts():
        text.set_color("#333333")
    fig.subplots_adjust(top=0.82)
    save(fig, "benchmark_thread_runtime")


def main():
    data = load_summary()
    plot_runtime(data)
    plot_thread_runtime(data)


if __name__ == "__main__":
    main()
