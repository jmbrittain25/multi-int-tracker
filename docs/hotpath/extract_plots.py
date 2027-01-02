#!/usr/bin/env python3
"""Draws the figures of EXTRACT.md from the results of scripts/hotpath/extract_eval.py.

    docs/hotpath/extract_plots.py --results /home/user/data/results/extract/extract.json --out docs/hotpath/plots

Writes extract-*.png. --tag adds a suffix, for results on other recordings (extract-<name>-<tag>.png).
"""
import argparse
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "text.color": INK,
    "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 160, "savefig.bbox": "tight", "lines.linewidth": 2,
})
MODES = ["ground", "maritime", "air"]
COLORS = {"ground": BLUE, "maritime": ORANGE, "air": AQUA}
GROUP_COLORS = [BLUE, ORANGE, AQUA]


def logx(ax):
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())


def title(fig, text):
    fig.suptitle(text, x=0.01, y=1.03, ha="left", color=INK)


def save(fig, out, name, tag):
    p = os.path.join(out, f"extract-{name}{'-' + tag if tag else ''}.png")
    fig.savefig(p)
    plt.close(fig)
    print(p)


def length_aspect(o, out, tag):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2), sharex=True)
    for j, mode in enumerate(MODES):
        L = o["length"][mode]
        for key, style, name in [("true_aspect", "-", "true aspect"), ("aspect_10deg_off", "--", "aspect 10° off")]:
            rows = L[key]["by_aspect"]
            x = [(a["aspect"][0] + a["aspect"][1]) / 2 for a in rows]
            ax = axes[0, j]
            ax.plot(x, [a["median_abs_rel_error"] for a in rows], style, color=BLUE, marker="o", ms=4,
                    label=f"median |error| / length, {name}")
            ax.plot(x, [a["median_rel_sigma"] for a in rows], style, color=ORANGE, marker="o", ms=4,
                    label=f"median stated σ / length, {name}")
            ax = axes[1, j]
            ax.plot(x, [a["in_1sigma"] for a in rows], style, color=BLUE, marker="o", ms=4, label=f"within 1σ, {name}")
            ax.plot(x, [a["in_2sigma"] for a in rows], style, color=AQUA, marker="o", ms=4, label=f"within 2σ, {name}")
        axes[0, j].set_title(f"{mode} mode", color=INK, loc="left")
        axes[0, j].set_ylim(0, None)
        ax = axes[1, j]
        for y in (0.68, 0.95):
            ax.axhline(y, color=GREY, lw=1, ls=":")
        ax.set_ylim(0.4, 1.02)
        ax.set_xlabel("aspect, degrees (0 ends on, 90 broadside)")
    axes[0, 0].set_ylabel("share of the true length")
    axes[1, 0].set_ylabel("share of looks\n(dotted: 0.68 and 0.95 of a Gaussian)")
    axes[0, 2].legend(fontsize=7, loc="upper left")
    axes[1, 2].legend(fontsize=7, loc="lower left")
    title(fig, "Length from one look: error and the stated sigma by aspect")
    save(fig, out, "length-aspect", tag)


def length_class(o, out, tag):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for j, mode in enumerate(MODES):
        ax = axes[j]
        rows = o["length"][mode]["by_class"]
        for k, g in enumerate(["ends on (0-30)", "oblique (30-60)", "broadside (60-90)"]):
            pts = [(r["length"], r["groups"][g]) for r in rows if g in r["groups"]]
            if not pts:
                continue
            x = [p[0] * (1 + 0.04 * (k - 1)) for p in pts]
            med = [p[1]["median"] / p[0] for p in pts]
            lo = [(p[1]["median"] - p[1]["q25"]) / p[0] for p in pts]
            hi = [(p[1]["q75"] - p[1]["median"]) / p[0] for p in pts]
            ax.errorbar(x, med, yerr=[lo, hi], fmt="o", ms=4, color=GROUP_COLORS[k], elinewidth=1.2, capsize=0, label=g)
        ax.axhline(0, color=GREY, lw=1)
        logx(ax)
        ax.set_title(f"{mode} mode", color=INK, loc="left")
        ax.set_xlabel("true length of the class, m")
    axes[0].set_ylabel("(estimate − true) / true\nmedian and quartiles")
    axes[2].legend(fontsize=7)
    title(fig, "Length error against the true length, by aspect (true aspect given)")
    save(fig, out, "length-class", tag)


def peaks(o, out, tag):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for j, mode in enumerate(MODES):
        ax = axes[j]
        rows = o["peaks"][mode]
        for key, c, name in [("peaks", BLUE, "peaks within 10 dB of the strongest"), ("all_peaks", ORANGE, "peaks within 30 dB")]:
            xs = [max(r["length"], 1.5) for r in rows]
            med = [r[key][1] for r in rows]
            lo = [r[key][1] - r[key][0] for r in rows]
            hi = [r[key][2] - r[key][1] for r in rows]
            ax.errorbar(xs, med, yerr=[lo, hi], fmt="o", ms=4, color=c, elinewidth=1.2, label=name)
        for r in rows:
            if r["class"] == "noise":
                ax.annotate("noise", (1.5, r["all_peaks"][1]), textcoords="offset points", xytext=(6, 4), fontsize=7, color=SOFT)
        logx(ax)
        ax.set_yscale("symlog", linthresh=10)
        ax.set_title(f"{mode} mode", color=INK, loc="left")
        ax.set_xlabel("true length of the class, m (noise at left)")
    axes[0].set_ylabel("bright points in one look\nmedian and quartiles")
    axes[0].legend(fontsize=7, loc="upper left")
    title(fig, "Scatterers counted on one profile against the size of the class")
    save(fig, out, "peaks", tag)


def noise_auc(o, out, tag):
    f = o["noise_scores"]["features"]
    modes = [m for m in MODES if m in f]
    names = sorted(f[modes[0]], key=lambda n: -(f[modes[0]][n]["auc"] or 0))
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for k, mode in enumerate(modes):
        y = [i + (k - 1) * 0.22 for i in range(len(names))]
        ax.plot([f[mode][n]["auc"] or 0.5 for n in names], y, "o", ms=5, color=COLORS[mode], label=f"{mode} mode")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("area under the ROC, noise against targets (0.5 = no help, 1 = perfect)")
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title("How well each feature of one look tells noise from targets", color=INK, loc="left")
    save(fig, out, "noise-auc", tag)


def noise_roc(o, out, tag):
    ns = o["noise_scores"]
    modes = [m for m in MODES if m in ns["roc"]]
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for mode in modes:
        c = ns["roc"][mode]["noise_prob"]
        ax.plot([max(v, 1e-5) for v in c["targets_lost"]], c["noise_dropped"], "-", color=COLORS[mode], lw=1.8, label=f"{mode}, probability")
        # The rules give a few levels only: each is a point, with nothing between.
        c = ns["roc"][mode]["noise_rules"]
        ax.plot([max(v, 1e-5) for v in c["targets_lost"]], c["noise_dropped"], "s", ms=5, mfc="white", mew=1.5, color=COLORS[mode],
                label=f"{mode}, rules (each level)")
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1)
    ax.set_xlabel("share of true detections dropped")
    ax.set_ylabel("share of noise dropped")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Dropping noise before the tracker, by search mode", color=INK, loc="left")
    save(fig, out, "noise-roc", tag)


def noise_kinds(o, out, tag):
    ks = o["noise_scores"]["kinds"]
    kinds = sorted(ks, key=lambda k: -ks[k]["n"])
    cols = min(4, len(kinds))
    rows = (len(kinds) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.4 * rows), sharex=True, sharey=True, squeeze=False)
    for i, kind in enumerate(kinds):
        ax = axes[i // cols, i % cols]
        k = ks[kind]
        c = k["roc"]["noise_prob"]
        ax.plot([max(v, 1e-5) for v in c["targets_lost"]], c["noise_dropped"], "-", color=BLUE, label="probability")
        c = k["roc"]["noise_rules"]
        ax.plot([max(v, 1e-5) for v in c["targets_lost"]], c["noise_dropped"], "s", ms=4, mfc="white", mew=1.3, color=ORANGE,
                label="rules (each level)")
        if "snr_low" in k["roc"]:
            c = k["roc"]["snr_low"]
            ax.plot([max(v, 1e-5) for v in c["targets_lost"]], c["noise_dropped"], "--", color=GREY, lw=1.5, label="SNR alone")
        modes = ", ".join(k["modes"])
        ax.set_title(f"{kind} ({k['n']}; {modes})", color=INK, loc="left", fontsize=8)
        ax.set_xscale("log")
        ax.set_xlim(1e-4, 1)
    for j in range(len(kinds), rows * cols):
        axes[j // cols, j % cols].axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("true detections dropped")
    for ax in axes[:, 0]:
        ax.set_ylabel("noise dropped")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    title(fig, "Dropping each kind of noise, against the true detections of its modes")
    save(fig, out, "noise-kinds", tag)


def calibration(o, out, tag):
    cal = o["noise_scores"]["calibration"]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls=":")
    for mode in [m for m in MODES if m in cal]:
        b = cal[mode]["bins"]
        ax.plot([x["predicted"] for x in b], [x["observed"] for x in b], "o-", ms=4, color=COLORS[mode],
                label=f"{mode} (ECE {cal[mode]['ece']:.3f})")
    ax.set_xlabel("stated probability of noise")
    ax.set_ylabel("share that was noise")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Calibration of the noise probability", color=INK, loc="left")
    save(fig, out, "noise-calibration", tag)


def rcs_aspect(o, out, tag):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for j, mode in enumerate(MODES):
        ax = axes[j]
        b = o["rcs"]["by_aspect"][mode]
        rows = b["rows"]
        x = [r["aspect"] for r in rows]
        ax.fill_between(x, [r["q10"] for r in rows], [r["q90"] for r in rows], color=COLORS[mode], alpha=0.15, lw=0, label="10th to 90th percentile")
        ax.fill_between(x, [r["q25"] for r in rows], [r["q75"] for r in rows], color=COLORS[mode], alpha=0.3, lw=0, label="quartiles")
        ax.plot(x, [r["median"] for r in rows], color=COLORS[mode], label="median")
        ax.axhline(0, color=GREY, lw=1)
        ax.set_title(f"{mode} mode: σ {b['sd_about_entity_mean_db']:.1f} dB about the mean", color=INK, loc="left")
        ax.set_xlabel("aspect, degrees (0 bow, 180 stern)")
        ax.set_xticks([0, 45, 90, 135, 180])
    axes[0].set_ylabel("RCS of a look − entity's mean, dB")
    axes[0].legend(fontsize=7, loc="lower left")
    title(fig, "Per-look RCS against the entity's own mean, by aspect")
    save(fig, out, "rcs-aspect", tag)


def stability(o, out, tag):
    bl = o["rcs"]["between_looks"]
    feats = ["rcs", "L", "min_length_m", "extent_m", "peaks", "top_share", "entropy", "peak_to_mean_db", "kurtosis"]
    label = {"rcs": "RCS", "L": "length (true aspect)", "min_length_m": "length, no aspect", "extent_m": "extent",
             "peaks": "peaks", "top_share": "top share", "entropy": "entropy", "peak_to_mean_db": "peak to mean",
             "kurtosis": "kurtosis"}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    for j, mode in enumerate(MODES):
        ax = axes[j]
        for k, (kind, c, name) in enumerate([("same_sensor_5min", BLUE, "same sensor, < 5 min"), ("other_sensor_5min", ORANGE, "other sensor, < 5 min")]):
            row = bl.get(kind, {}).get(mode, {})
            xs = [row[f]["ratio"] if f in row else None for f in feats]
            ys = [i + (k - 0.5) * 0.3 for i in range(len(feats))]
            ax.plot([x for x in xs if x is not None], [y for x, y in zip(xs, ys) if x is not None], "o", ms=5, color=c, label=name)
        ax.axvline(1, color=GREY, lw=1, ls=":")
        logx(ax)
        ax.set_title(f"{mode} mode", color=INK, loc="left")
        ax.set_xlabel("spread between entities ÷\nchange between looks")
    axes[0].set_yticks(range(len(feats)))
    axes[0].set_yticklabels([label[f] for f in feats])
    axes[0].invert_yaxis()
    axes[2].legend(fontsize=7, loc="lower right")
    title(fig, "How steady each measure is for one entity, against how much entities differ (higher is better)")
    save(fig, out, "stability", tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    o = json.load(open(a.results))
    for f in [length_aspect, length_class, peaks, noise_auc, noise_roc, noise_kinds, calibration, rcs_aspect, stability]:
        f(o, a.out, a.tag)


if __name__ == "__main__":
    main()
