#!/usr/bin/env python3
"""Draws the figures of the two fixed faults of the checks in ROBUSTNESS.md: how the
classifier was judged, and the trust in addresses during ic20, before and after.

    scripts/studies/fixes.py --before <results of the first version> --after <results now> --out docs/studies/plots

Each folder holds the results of robustness.py (<scenario>-trust.json).
"""
import argparse
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "text.color": INK,
    "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 160, "savefig.bbox": "tight",
})
FOLDERS = {}


def load(label, name):
    p = os.path.join(FOLDERS[label], f"{name}-trust.json")
    return json.load(open(p)) if os.path.exists(p) else None


def classifier_figure():
    names = ["clean", "ft20", "ic20", "offsets"]
    titles = {"clean": "clean", "ft20": "20 % false types", "ic20": "20 % changed\naddresses", "offsets": "sensor offsets"}
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ys = list(range(len(names)))[::-1]
    shown = []
    for y, n in zip(ys, names):
        b, a = load("base", n), load("new", n)
        if not b or not a:
            continue
        shown.append((y, titles[n]))
        cb = b["Checks"]["Classifiers"]["classification/ATR-OPTICAL"]
        ca = a["Checks"]["Classifiers"]["classification/ATR-OPTICAL"]
        ax.plot([cb["Estimated"], ca["Estimated"]], [y, y], color=GRID, lw=3, zorder=1)
        ax.scatter([cb["Truly"]], [y], marker="|", s=300, color=INK, zorder=4, linewidth=2)
        ax.scatter([cb["Estimated"]], [y], color=GREY, s=64, zorder=3, edgecolor="white", linewidth=1.5)
        ax.scatter([ca["Estimated"]], [y], color=BLUE, s=64, zorder=3, edgecolor="white", linewidth=1.5)
        tr = ax.get_yaxis_transform()
        ax.text(1.03, y + 0.15, f"before: {cb['N']} judged, {cb['Blamed']} wrongly blamed", transform=tr, fontsize=8, color=SOFT, va="center")
        ax.text(1.03, y - 0.15, f"after: {ca['N']} judged, {ca['Blamed']} wrongly blamed", transform=tr, fontsize=8, color=INK, va="center")
    ax.set_yticks([y for y, _ in shown], [t for _, t in shown])
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlim(0.6, 1.0)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("share of the optical classifier's answers that are right")
    ax.grid(axis="y", visible=False)
    ax.scatter([], [], color=GREY, s=64, label="estimated by the checks, before")
    ax.scatter([], [], color=BLUE, s=64, label="after")
    ax.scatter([], [], marker="|", s=200, color=INK, label="truth, all of its answers")
    ax.legend(loc="upper center", bbox_to_anchor=(0.62, 1.2), ncol=3, fontsize=8.5)
    fig.savefig(os.path.join(OUT, "classifier.png"))
    plt.close(fig)


def history(r, feed, claim):
    h = [x for x in (r["Checks"].get("History") or []) if x["feed"] == feed and x["claim"] == claim]
    t0 = h[0]["t"] if h else None
    import datetime as dt
    f = lambda s: dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    return [(f(x["t"]) - f(t0)).total_seconds() / 3600 for x in h], [x["trust"] for x in h]


def identity_figure():
    b, a, c = load("base", "ic20"), load("new", "ic20"), load("new", "clean")
    if not b or not a:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for r, color, label, ls in ((b, GREY, "before", "-"), (a, BLUE, "after", "-")):
        xs, ys = history(r, "self_reports", "identity")
        ax.plot(xs, ys, color=color, lw=2, ls=ls)
        ax.text(xs[-1] + 0.05, ys[-1], label, color=SOFT, fontsize=8, va="center")
    ax.set_xlabel("hours into the run, 20 % of senders taking a new address")
    ax.set_ylabel("trust in the addresses of self reports")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlim(0, 4.5)
    ax.grid(axis="x", visible=False)
    fig.savefig(os.path.join(OUT, "identity.png"))
    plt.close(fig)


def main():
    global OUT
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--before", required=True)
    p.add_argument("--after", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    FOLDERS["base"], FOLDERS["new"], OUT = a.before, a.after, a.out
    os.makedirs(OUT, exist_ok=True)
    classifier_figure()
    identity_figure()


if __name__ == "__main__":
    main()
