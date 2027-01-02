#!/usr/bin/env python3
"""Figures of docs/hotpath/RCS.md, from the JSON of rcs_pairs.py and fusion eval.

    python3 docs/hotpath/rcs_plots.py /home/user/data/results/rcs docs/hotpath/plots

The folder holds pairs-normal.json and pairs-harsh.json (rcs_pairs.py, learned
on the base run, judged on the test run) and runs/*.json (fusion eval -hot).
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
KINDS = ["maritime", "ground", "air"]
WAYS = ["none", "rcs-off", "rcs-on", "rcs-gated", "length", "length-shape", "length-gated"]


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def mid(b):
    return (b["lo"] + min(b["hi"], 2 * b["lo"] + 10)) / 2 if b["hi"] > 100 else (b["lo"] + b["hi"]) / 2


def spread(folder, out):
    """How far apart two looks of one entity lie in RCS, against the change of
    aspect, of grazing and the time, beside the spread between entities."""
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharey="row")
    for row, (label, key, xlab) in enumerate([("aspect", "daspect", "change of the side seen, degrees"), ("grazing", "dgraz", "change of grazing angle, degrees")]):
        for col, kind in enumerate(KINDS):
            ax = axes[row][col]
            style(ax)
            for name, color in (("normal", BLUE), ("harsh", ORANGE)):
                p = json.load(open(os.path.join(folder, f"pairs-{name}.json")))
                s = p["spread"]["same"][kind]["rcs"][key]
                xs = [mid(b) for b in s]
                ax.plot(xs, [b["sd"] for b in s], color=color, lw=2, marker="o", ms=4, label=f"same entity, {name} RCS")
                near = p["spread"]["near"][kind]["rcs"]["all"]["sd"]
                ax.axhline(near, color=color, lw=1.2, ls="--", label=f"two entities within 5 km and 10 min, {name}")
            ax.set_xscale("log")
            ax.set_xlabel(xlab, fontsize=8, color=INK2)
            if col == 0:
                ax.set_ylabel("sd of the RCS difference, dB", fontsize=8, color=INK2)
            if row == 0:
                ax.set_title(kind, fontsize=10, color=INK)
    axes[0][0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("Two looks of the same entity differ in RCS by more the more their geometry differs (test run)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "rcs-spread.png"), dpi=130)
    plt.close(fig)


def evidence(folder, out):
    """Share of same-entity pairs that a feature scores against, by geometry."""
    feats = [("rcs", "RCS"), ("length", "length, look()"), ("hrr_length", "length, internal/hrr"), ("top_share", "top share")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for col, kind in enumerate(KINDS):
        ax = axes[col]
        style(ax)
        width = 0.2
        for i, (f, label) in enumerate(feats):
            for j, (name, color) in enumerate((("normal", BLUE), ("harsh", ORANGE))):
                p = json.load(open(os.path.join(folder, f"pairs-{name}.json")))
                r = p["evidence"][kind].get(f)
                if not r:
                    continue
                v = [x["wrong_same"] if x else 0 for x in r["blind_by_geometry"]]
                xs = [g + (i - 1.5) * width for g in range(3)]
                lab = name if i == 0 and col == 0 else None
                if j == 0:
                    ax.bar(xs, v, width * 0.9, color=BLUE if f == "rcs" else "#84b9f3", label=lab, edgecolor="white", lw=0.5)
                else:
                    ax.scatter(xs, v, color=color, s=14, zorder=3, label=lab)
        ax.set_xticks(range(3), ["similar geometry", "near", "different"], fontsize=8)
        ax.set_title(kind, fontsize=10, color=INK)
        if col == 0:
            ax.set_ylabel("same-entity pairs scored against", fontsize=8, color=INK2)
    fig.text(0.5, 0.01, "bars: normal RCS, dots: harsh RCS; in each group, left to right: " + ", ".join(l for _, l in feats)
             + ". Similar: side within 5 and grazing within 3 degrees; near: within 20 and 6.", ha="center", fontsize=7, color=INK2)
    fig.suptitle("A single ratio for all geometries speaks against the same entity more often when the geometry changed", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(os.path.join(out, "rcs-evidence.png"), dpi=130)
    plt.close(fig)


def runs(folder):
    o = {}
    for f in glob.glob(os.path.join(folder, "runs", "*.json")):
        name = os.path.basename(f)[:-5]
        o[name] = json.load(open(f))
    return o


def results(folder, out):
    rs = runs(folder)
    if not rs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    for col, (key, title) in enumerate((("Tracker", "tracker alone"), ("Fused", "with fusion"))):
        ax = axes[col]
        style(ax)
        for j, (name, color) in enumerate((("normal", BLUE), ("harsh", ORANGE))):
            xs, ys = [], []
            for i, w in enumerate(WAYS):
                r = rs.get(f"w1-{name}-{w}")
                if r:
                    xs.append(i + (j - 0.5) * 0.36)
                    ys.append(r[key]["F1"])
            ax.bar(xs, ys, 0.34, color=color, label=f"{name} RCS", edgecolor="white", lw=0.5)
            for i, w in enumerate(WAYS):
                r = rs.get(f"w2-{name}-{w}")
                if r:
                    ax.scatter(i + (j - 0.5) * 0.36, r[key]["F1"], marker="_", s=120, color=INK, zorder=3,
                               label="hours 6 to 12" if (i == 0 and j == 0 and col == 0) else None)
        ax.set_xticks(range(len(WAYS)), WAYS, fontsize=8, rotation=20)
        lo = min(r[key]["F1"] for r in rs.values()) - 0.02
        ax.set_ylim(max(0, lo), None)
        ax.set_title(f"identity F1, {title}", fontsize=10, color=INK)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Features in the state of the MHT's tracks: test run, first 6 hours (bars), hours 6 to 12 (ticks)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "rcs-f1.png"), dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for col, (title, get) in enumerate((("CPU in the features, µs for each detection", lambda r: r["Hot"]["PerDetection"]),
                                        ("state of a track at a handoff, bytes (median)", lambda r: r["Hot"]["Handoff"][0]))):
        ax = axes[col]
        style(ax)
        xs, ys = [], []
        for i, w in enumerate(WAYS[1:]):
            r = rs.get(f"w1-normal-{w}")
            if r and r.get("Hot"):
                xs.append(i)
                ys.append(get(r))
        ax.bar(xs, ys, 0.6, color=BLUE, edgecolor="white", lw=0.5)
        for x, y in zip(xs, ys):
            ax.text(x, y, f"{y:.0f}", ha="center", va="bottom", fontsize=7, color=INK)
        ax.set_xticks(range(len(WAYS) - 1), WAYS[1:], fontsize=8, rotation=20)
        ax.set_title(title, fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "rcs-cost.png"), dpi=130)
    plt.close(fig)


def heading(folder, out):
    f = os.path.join(folder, "heading-s7.json")
    if not os.path.exists(f):
        return
    h = json.load(open(f))
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    style(ax)
    for kind, color in zip(KINDS, (BLUE, ORANGE, AQUA)):
        for err, ls in (("0.0", "-"), ("0.3", ":")):
            r = h[kind][f"length_error_{err}"]["heading_within_20_by_true"]
            xs = [7.5 + 15 * i for i in range(len(r))]
            ax.plot(xs, list(r.values()), color=color, lw=2, ls=ls, marker="o" if ls == "-" else None, ms=4,
                    label=f"{kind}, length {'known' if err == '0.0' else 'known to 30 %'}")
    ax.set_xlabel("true aspect folded to 0 (end on) to 90 (broadside), degrees", fontsize=8, color=INK2)
    ax.set_ylabel("share of looks within 20 degrees", fontsize=8, color=INK2)
    ax.set_title("Heading from one look's extent and the sign of its range rate", fontsize=10, color=INK)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "rcs-heading.png"), dpi=130)
    plt.close(fig)


def main():
    folder, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    spread(folder, out)
    evidence(folder, out)
    heading(folder, out)
    results(folder, out)


if __name__ == "__main__":
    main()
