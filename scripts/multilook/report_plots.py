"""Plots of the multi-look report (docs/studies/MULTILOOK.md), from score.json files of score.py.

  python3 scripts/multilook/report_plots.py OUTDIR SCORE.json [SCORE.json ...]
  python3 scripts/multilook/report_plots.py --noise OUTDIR RATIO=SCORE.json [RATIO=SCORE.json ...]

Methods are taken from all files given; a later file wins for a method that two name.
With --noise, each file is the score of one false alarm ratio (the same seed).
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = ["library", "library-simulator", "single", "single_shares", "classic", "learned-single", "learned"]
TITLE = {
    "library": "library (taught), look by look",
    "library-simulator": "simulator's own library, look by look",
    "single": "one-look length, combined",
    "single_shares": "one-look length with typical width",
    "classic": "classic multi-look fit",
    "learned-single": "learned, look by look",
    "learned": "learned set model",
    "learned-noise": "learned set model, taught the new noise",
}
# Categorical slots in fixed order (the validated default palette).
COLOR = {"library": "#257de0", "library-simulator": "#f47230", "single": "#00b894", "single_shares": "#f2a600",
         "classic": "#ee7fac", "learned-single": "#008a17", "learned": "#6a4ce2", "learned-noise": "#ec4647"}
INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def bars(out, scores, kind, panels, fname, title, xlabel, lower_better=False):
    methods = [m for m in ORDER if m in scores]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels) + 2.2, 0.42 * len(methods) + 1.4), sharey=True)
    for ax, (label, get) in zip(axes, panels):
        vals = [get(scores[m][kind]) for m in methods]
        y = range(len(methods))
        ax.barh(y, vals, height=0.62, color=[COLOR[m] for m in methods])
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.2f}" if lower_better else f" {v:.3f}", va="center", fontsize=8, color=INK)
        ax.set_title(label, fontsize=10, color=INK)
        ax.set_xlim(0, max(vals) * 1.25 if lower_better else min(1.15, max(vals) * 1.25))
        style(ax)
        ax.invert_yaxis()
    axes[0].set_yticks(range(len(methods)), [TITLE[m] for m in methods], fontsize=9, color=INK)
    fig.supxlabel(xlabel, fontsize=9, color=MUTED)
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f"{out}/{fname}", dpi=110)
    plt.close(fig)


def by_looks(out, scores, kind, key, fname, title, ylabel):
    bins = ["1", "2", "3-4", "5-8", "9-16", "17+"]
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    for m in [m for m in ORDER if m in scores]:
        b = scores[m][kind]["by_n"]
        xs = [i for i, k in enumerate(bins) if k in b and b[k]["groups"] >= 30]
        ys = [b[bins[i]][key] for i in xs]
        ax.plot(xs, ys, color=COLOR[m], linewidth=2, marker="o", markersize=5, label=TITLE[m])
    ax.set_xticks(range(len(bins)), bins)
    ax.set_xlabel("looks in the group (track, 30 minutes)", fontsize=9, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(f"{out}/{fname}", dpi=110)
    plt.close(fig)


def spread(ys, gap):
    """End labels pushed apart so that none overlap: the same order, at least gap apart."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in zip(order, order[1:]):
        out[b] = max(out[b], out[a] + gap)
    return out


def noise(out, files):
    ratios, scores = [], []
    for f in files:
        r, path = f.split("=", 1)
        ratios.append(r)
        scores.append(json.load(open(path)))
    label = dict(TITLE, single_shares="classic rules, one look at a time")
    panels = [("class right, one track over 30 minutes", "class_top1", ["library", "classic", "learned", "learned-noise"], (0.5, 1.0)),
              ("noise ROC AUC of the looks in those tracks", "noise_auc", ["single_shares", "classic", "learned", "learned-noise"], (0.5, 1.0))]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6))
    x = list(range(len(ratios)))
    handles = {}
    for ax, (title, key, methods, ylim) in zip(axes, panels):
        ends = []
        for m in methods:
            ys = [s[m]["window"].get(key, float("nan")) if m in s else float("nan") for s in scores]
            (h,) = ax.plot(x, ys, color=COLOR[m], linewidth=2, marker="o", markersize=6, label=label[m])
            handles[label[m]] = h
            ends.append(ys[-1])
        for v, at in zip(ends, spread(ends, 0.022 * (ylim[1] - ylim[0]) / 0.5)):
            ax.text(x[-1] + 0.08, at, f"{v:.2f}", va="center", fontsize=8, color=INK)
        ax.set_xticks(x, ratios)
        ax.set_xlim(-0.2, len(ratios) - 0.6)
        ax.set_ylim(*ylim)
        ax.set_xlabel("false alarms for each true detection", fontsize=9, color=MUTED)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
    fig.legend(list(handles.values()), list(handles.keys()), fontsize=8, frameon=False, loc="lower center", ncol=3)
    fig.suptitle("Seed 7 with the new noise kinds, readers fitted or taught on seed 3", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(f"{out}/noise-ratio.png", dpi=110)
    plt.close(fig)


def main(out, files):
    scores = {}
    for f in files:
        scores.update(json.load(open(f)))
    d = lambda k: (lambda m: m["class_top1_by_domain"].get(k, float("nan")))
    bars(out, scores, "window", [("all", lambda m: m["class_top1"]), ("ground", d("ground")), ("maritime", d("maritime")), ("air", d("air"))],
         "methods-class.png", "Class right, one track over 30 minutes (seed 7, today's noise)", "share of groups whose likeliest class is the true one")
    bars(out, scores, "window", [("length", lambda m: m["length_rel_err_median"]), ("width", lambda m: m["width_rel_err_median"])],
         "methods-size.png", "Size error, one track over 30 minutes (seed 7)", "median |estimate - truth| / truth", lower_better=True)
    by_looks(out, scores, "window", "length_rel_err_median", "looks-length.png", "What more looks bring: length", "median relative length error")
    by_looks(out, scores, "window", "class_top1", "looks-class.png", "What more looks bring: class", "share with the right class")


if __name__ == "__main__":
    if sys.argv[1] == "--noise":
        noise(sys.argv[2], sys.argv[3:])
    else:
        main(sys.argv[1], sys.argv[2:])
