#!/usr/bin/env python3
"""Plots of the noise study on the hot path (docs/hotpath/NOISE.md), from the JSON of fusion hotpath.

    python3 docs/hotpath/noise_plots.py --dir /home/user/data/results/noise/s3 --tag s3 --out docs/hotpath/plots

--dir holds one folder per ratio of noise to true detections, named r<ratio> (r0.1, r1, r3, r10), each with one
<setting>.json per run (scripts/hotpath/noise_sweep.sh). It writes noise-<tag>-*.png and prints a table in Markdown.
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Categorical slots in fixed order (the validated default palette of the plotting guide).
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load(d):
    runs = {}
    for f in glob.glob(os.path.join(d, "r*", "*.json")):
        ratio = float(os.path.basename(os.path.dirname(f))[1:])
        name = os.path.basename(f)[:-5]
        try:
            runs.setdefault(name, {})[ratio] = json.load(open(f))
        except json.JSONDecodeError:
            pass
    return runs


def style(ax, title, ylabel, logx=True):
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    if logx:
        ax.set_xscale("log")
        ax.set_xlabel("noise detections for each true one", color=INK2, fontsize=9)
    ax.grid(color=GRID, linewidth=0.6)
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)


def series(runs, names, get):
    for i, n in enumerate(names):
        if n not in runs:
            continue
        xs = sorted(runs[n])
        yield i, n, xs, [get(runs[n][x]) for x in xs]


def lines(ax, runs, names, get):
    for i, n, xs, ys in series(runs, names, get):
        ax.plot(xs, ys, color=SLOTS[i % len(SLOTS)], linewidth=2, marker="o", markersize=5, label=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="docs/hotpath/plots")
    ap.add_argument("--gates", default="none-fixed,none-learn,snr-drop,rules-drop,prob-drop,prob-hybrid,cnn-drop,oracle-99-1")
    a = ap.parse_args()
    runs = load(a.dir)
    os.makedirs(a.out, exist_ok=True)
    gates = [g for g in a.gates.split(",") if g in runs]

    # Quality: F1 and tracks of noise against the ratio.
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    lines(ax[0], runs, gates, lambda r: r["Quality"]["Identity"]["F1"])
    style(ax[0], "Identity F1 of the tracker alone", "F1")
    lines(ax[1], runs, gates, lambda r: r["Quality"]["NoiseTrackSeconds"] / 3600)
    style(ax[1], "Tracks made mostly of noise", "track-hours")
    ax[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f"noise-{a.tag}-quality.png"), dpi=130)

    # Cost: CPU for each detection and latency.
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    lines(ax[0], runs, gates, lambda r: r["CPU"]["PerDetection"])
    style(ax[0], "CPU for each detection, gate and MHT, one core", "µs")
    lines(ax[1], runs, gates, lambda r: r["Queue"]["Update"]["P99"])
    style(ax[1], "Latency p99, measurement to a shown track's point", "s")
    ax[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f"noise-{a.tag}-cost.png"), dpi=130)

    # Load over time at the highest ratio: leaves and clusters, without a gate and behind gates.
    top = max((x for n in gates for x in runs[n]), default=None)
    if top is not None:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        for i, n, _, _ in series(runs, gates, lambda r: 0):
            r = runs[n].get(top)
            if not r or not r["Load"]["Samples"]:
                continue
            t = [s["T"] / 3600 for s in r["Load"]["Samples"]]
            ax[0].plot(t, [s["Leaves"] for s in r["Load"]["Samples"]], color=SLOTS[i % len(SLOTS)], linewidth=2, label=n)
            ax[1].plot(t, [s["Clusters"] for s in r["Load"]["Samples"]], color=SLOTS[i % len(SLOTS)], linewidth=2, label=n)
        style(ax[0], f"Leaves held, {top:g} noise for each true", "leaves", logx=False)
        style(ax[1], f"Clusters held, {top:g} noise for each true", "clusters", logx=False)
        for x in ax:
            x.set_xlabel("hours", color=INK2, fontsize=9)
        ax[1].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"noise-{a.tag}-load.png"), dpi=130)

    # What a gate is worth: the oracle's operating points.
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    k = 0
    for lose in ["1", "5"]:
        for ratio in sorted({x for n in runs for x in runs[n]}):
            pts = []
            for catch, c in [("90", 0.9), ("99", 0.99), ("999", 0.999)]:
                r = runs.get(f"oracle-{catch}-{lose}", {}).get(ratio)
                if r:
                    pts.append((1 - c, r["Quality"]["Identity"]["F1"], r["CPU"]["PerDetection"]))
            if not pts:
                continue
            col = SLOTS[sorted({x for n in runs for x in runs[n]}).index(ratio) % len(SLOTS)]
            ls = "-" if lose == "1" else "--"
            ax[0].plot([p[0] for p in pts], [p[1] for p in pts], color=col, linestyle=ls, linewidth=2, marker="o", markersize=5,
                       label=f"ratio {ratio:g}, {lose} % true lost")
            ax[1].plot([p[0] for p in pts], [p[2] for p in pts], color=col, linestyle=ls, linewidth=2, marker="o", markersize=5)
            base = runs.get("none-learn", {}).get(ratio)
            if base and lose == "1":
                ax[0].axhline(base["Quality"]["Identity"]["F1"], color=col, linewidth=0.8, linestyle=":")
            k += 1
    style(ax[0], "Oracle gate: F1 (dotted: no gate)", "F1")
    style(ax[1], "Oracle gate: CPU for each detection", "µs")
    for x in ax:
        x.set_xscale("log")
        x.set_xlabel("share of noise let through", color=INK2, fontsize=9)
    if k:
        ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f"noise-{a.tag}-oracle.png"), dpi=130)

    # The table.
    print("| Setting | Ratio | F1 | Purity | Tracked | Noise tracks (h) | True lost | Noise kept | Most leaves | CPU µs/det | "
          "Latency p99 shown / new (s) | Keeps up | Cores at peak |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n in sorted(runs):
        for x in sorted(runs[n]):
            r = runs[n][x]
            q, l, c, w = r["Quality"], r["Load"], r["CPU"], r["Queue"]
            fin = "" if r.get("Finished", True) else f" (stopped at {r['Minutes']:.0f} min)"
            print(f"| {n}{fin} | {x:g} | {q['Identity']['F1']:.3f} | {q['Identity']['Purity']:.3f} | {q['Tracked']:.3f} | "
                  f"{q['NoiseTracks']} ({q['NoiseTrackSeconds'] / 3600:.0f}) | {r['TrueLost']} | {r['NoiseKept']} | "
                  f"{l['Most']['Leaves']} | {c['PerDetection']:.0f} | {w['Update']['P99']:.0f} / {w['New']['P99']:.0f} | "
                  f"{'yes' if w['KeepsUp'] else 'no'} | {w['Cores']:.3f} |")


if __name__ == "__main__":
    main()
