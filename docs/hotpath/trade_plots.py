#!/usr/bin/env python3
"""The trade-study figure of docs/hotpath/REPORT.md: the tracker's gain in identity F1
over no features, for each way and each RCS model.

    tar xzf docs/hotpath/results/runs.tar.gz -C data/
    python3 docs/hotpath/trade_plots.py data/runs docs/hotpath/plots

The folder holds rcs/lab/w1-{normal,harsh}-<way>.json and
rcs/sim/sim-{off,harsh}-<way>.json (fusion eval -hot <way>).
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots 1 to 4 of the palette of the other figures, in fixed order.
ARMS = [
    ("lab, normal RCS (6 h)", "rcs/lab/w1-normal-%s.json", "#257de0"),
    ("lab, harsh RCS (6 h)", "rcs/lab/w1-harsh-%s.json", "#f47230"),
    ("simulator, fluctuation off (4 h)", "rcs/sim/sim-off-%s.json", "#00b894"),
    ("simulator, harsh fluctuation (4 h)", "rcs/sim/sim-harsh-%s.json", "#f2a600"),
]
WAYS = ["rcs-on", "rcs-off", "rcs-gated", "length", "learned"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load(folder, pattern, way):
    p = os.path.join(folder, pattern % way)
    return json.load(open(p)) if os.path.exists(p) else None


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def main():
    folder, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    width = 0.19
    for col, (key, title) in enumerate((("Tracker", "tracker alone"), ("Fused", "with the fusion behind it"))):
        ax = axes[col]
        style(ax)
        for j, (label, pattern, color) in enumerate(ARMS):
            base = load(folder, pattern, "none")
            if base is None:
                continue
            for i, w in enumerate(WAYS):
                x = i + (j - 1.5) * (width + 0.01)
                r = load(folder, pattern, w)
                if r is None:
                    ax.text(x, 0.001, "not run", rotation=90, ha="center", va="bottom", fontsize=6, color=INK2)
                    continue
                ax.bar(x, r[key]["F1"] - base[key]["F1"], width, color=color, edgecolor="white", lw=1,
                       label=label if i == 0 else None)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(range(len(WAYS)), WAYS, fontsize=8)
        ax.set_ylabel("identity F1, gain over no features", fontsize=8, color=INK2)
        ax.set_title(title, fontsize=10, color=INK)
    axes[0].legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle("Features in the state of the MHT's tracks, test seed 7, clean days", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "trade-gain.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
