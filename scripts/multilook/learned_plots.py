"""Plots of the learned extractors on seed 7: single-look (summed naively)
against the set net, by the number of looks, from learned_eval.py's sizes.json.

  python3 scripts/multilook/learned_plots.py sizes.json OUTDIR
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"learned-single": "#257de0", "learned": "#f47230"}
LABELS = {"learned-single": "single looks, summed", "learned": "set net (attention)"}


def main(path, outdir):
    r = json.load(open(path))
    os.makedirs(outdir, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.9), dpi=110)
    panels = [("class_top1", None, "class right (top 1), all"), ("class_top1", "ground", "class right, ground"),
              ("class_top1", "maritime", "class right, maritime"), ("length_rel_err_median", None, "median length error (share)")]
    for ax, (key, dom, title) in zip(axes, panels):
        for name, res in r.items():
            ns = sorted(res, key=int)
            y = [res[n][key] if dom is None else res[n]["class_top1_by_domain"][dom] for n in ns]
            ax.plot([int(n) for n in ns], y, marker="o", ms=7, lw=2, color=COLORS.get(name, "#666666"), label=LABELS.get(name, name))
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
        ax.set_xlabel("looks in the set", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=9, frameon=False)
    fig.suptitle("Seed 7: what more looks of one entity bring (random subsets of truth groups of 16+ looks)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "learned_by_size.png"))
    print("wrote", os.path.join(outdir, "learned_by_size.png"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
