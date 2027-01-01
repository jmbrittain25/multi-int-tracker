#!/usr/bin/env python3
"""Plots of the library study and the trade study (LIBRARY.md, TRADE.md).

    python3 docs/fusion/library_plots.py <folder with t-*.json and trade.json> <folder for PNGs>

The JSON files are what `fusion eval -o` and `fusion trade -o` write; their
names say the library and the way, as t-<library>-<way>.json.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY, GREEN = "#3b6fb6", "#e08a2c", "#9a9a9a", "#4c9a5b"


def load(name):
    p = os.path.join(src, f"t-{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def bars(ax, labels, series, colors, fmt="{:.2f}"):
    n = len(series)
    w = 0.8 / n
    for i, (name, vals) in enumerate(series):
        xs = [j + (i - (n - 1) / 2) * w for j in range(len(labels))]
        b = ax.bar(xs, [v if v is not None else 0 for v in vals], w, label=name, color=colors[i])
        for x, v in zip(xs, vals):
            if v is not None:
                ax.text(x, v, fmt.format(v), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(labels)), labels)


# 1. How optimistic the simulator's library is.
libs = [("sim", "Simulator's\nown model"), ("taught", "Physics, taught\nby self reports"), ("generic", "Physics\nonly")]
runs = [(lab, load(f"{k}-none")) for k, lab in libs]
runs = [(lab, r) for lab, r in runs if r]
if runs:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    labels = [lab for lab, _ in runs]
    bars(axes[0], labels, [("class right", [r["Class"]["Top"] for _, r in runs])], [BLUE], "{:.0%}")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Class right, fused entities")
    bars(axes[1], labels, [("identity F1", [r["Fused"]["F1"] for _, r in runs]), ("purity", [r["Fused"]["Purity"] for _, r in runs])], [BLUE, ORANGE])
    axes[1].set_ylim(0.5, 1.08)
    axes[1].legend(loc="upper center", ncol=2, frameon=False)
    axes[1].set_title("Identities, fused")
    fig.suptitle("The same fusion with three libraries (test, 6 h, MHT)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(dst, "library-optimism.png"), dpi=130)

# 2. The trade study: what each way brings, with the right and a wrong library.
ways = [("none", "(a) fusion\nonly"), ("state", "(b) state\nin track"), ("hints", "(c) hints\nper round"), ("attributes", "(e) RCS, length\nin state")]
right = [load(f"taught-{w}") for w, _ in ways]
wrong = [load(f"wrong-{w}") if w != "attributes" else None for w, _ in ways]
if any(right):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    labels = [lab for _, lab in ways]
    for ax, key, title in [(axes[0], "Tracker", "Tracker alone"), (axes[1], "Fused", "With the fusion")]:
        bars(ax, labels, [("taught library", [r[key]["F1"] if r else None for r in right]),
                          ("spoilt by 4 dB", [r[key]["F1"] if r else None for r in wrong])], [BLUE, ORANGE], "{:.3f}")
        lo = min(r[key]["F1"] for r in right + wrong if r)
        hi = max(r[key]["F1"] for r in right + wrong if r)
        ax.set_ylim(lo - 0.03, hi + 0.03)
        ax.set_title(f"Identity F1, {title.lower()}")
    axes[0].legend(loc="upper left", frameon=False, fontsize=9)
    fig.suptitle("Features on the hot path (test, 6 h, MHT)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(dst, "trade-f1.png"), dpi=130)

# 3. What each way costs.
t = os.path.join(src, "trade.json")
if os.path.exists(t):
    tr = json.load(open(t))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1.5]})
    pc = {p["Way"]: p for p in tr["Pairs"]}
    names = [("state", "(b) state"), ("hints", "(c) hints,\n(d) service"), ("attributes", "(e) RCS,\nlength")]
    vals = [pc[k]["Compare"] + pc[k]["Take"] for k, _ in names if k in pc]
    bars(axes[0], [lab for k, lab in names if k in pc], [("CPU", vals)], [BLUE], "{:.0f} µs")
    axes[0].set_title("CPU for one pair of track and detection")
    axes[0].set_ylabel("µs")
    lat = [l for l in tr["Latency"]]
    labels = [f"{l['Rate']:.0f}/s\n{'scored' if l['Scoring'] else 'net'}" for l in lat]
    bars(axes[1], labels, [("p50", [l["P50"] for l in lat]), ("p99", [l["P99"] for l in lat])], [BLUE, ORANGE], "{:.1f}")
    axes[1].set_ylabel("ms")
    axes[1].set_yscale("log")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].set_title("(d) one call to a scoring service, local HTTP")
    fig.tight_layout()
    fig.savefig(os.path.join(dst, "trade-cost.png"), dpi=130)
print("plots in", dst)
