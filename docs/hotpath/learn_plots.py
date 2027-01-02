#!/usr/bin/env python3
"""Plots of the learned single-look models (LEARN.md).

    python3 docs/hotpath/learn_plots.py /home/user/data/results/learn/learn.json docs/hotpath/plots [prefix]

The JSON is what scripts/hrr/evaluate.py writes. The PNGs are named
<prefix>-*.png, learn by default.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
prefix = sys.argv[3] if len(sys.argv) > 3 else "learn"
os.makedirs(dst, exist_ok=True)
res = json.load(open(src))
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})
# Categorical slots in a fixed order; a model keeps its colour in every plot.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#8c8c8c"
LABEL = {"cnn": "CNN", "cnn-aspect": "CNN + tracker aspect", "gbt": "Boosted trees", "lr": "Logistic", "snr": "SNR alone",
         "rules": "Hand rules", "rcs difference": "RCS difference", "classical features": "Classical features",
         "cnn length": "CNN length", "classical (true aspect)": "Classical, true aspect"}
order = list(res["noise"]["models"])
extra = [k for k in res["embed"]["models"]] + list(res["length"]["models"])
COLOR = {}
for k in order + extra:
    base = k.split(" (")[0]
    if base in COLOR:
        continue
    COLOR[base] = SLOTS[len(COLOR) % len(SLOTS)] if len(COLOR) < len(SLOTS) else GREY


def color(k):
    return COLOR.get(k.split(" (")[0], GREY)


def label(k):
    base, _, rest = k.partition(" (")
    return LABEL.get(base, base) + (f" ({rest}" if rest else "")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(dst, f"{prefix}-{name}.png"), dpi=130)
    plt.close(fig)


def roc_panel(ax, block, title):
    for k in order:
        v = block.get(k)
        if not v:
            continue
        lost = np.array(v["roc"]["lost"], float)
        drop = np.array(v["roc"]["dropped"], float)
        ax.plot(np.maximum(lost, 1e-5), drop, color=color(k), lw=2, label=f"{label(k)} (AUC {v['auc']:.4f})")
    n = next((v for v in block.values() if v), None)
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("share of true detections dropped")
    ax.set_ylabel("share of noise dropped")
    if n:
        title += f"\n{n['n_noise']:,} noise, {n['n_true']:,} true"
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="lower right")


# 1. ROC of noise, overall and by mode.
nz = res["noise"]
modes = sorted(nz["by_mode"])
fig, axes = plt.subplots(1, 1 + len(modes), figsize=(4.2 * (1 + len(modes)), 4.2))
roc_panel(axes[0], nz["overall"], "All modes")
for ax, m in zip(axes[1:], modes):
    roc_panel(ax, nz["by_mode"][m], f"{m.capitalize()} search")
fig.suptitle("Dropping noise by one look: what each model costs in true detections (test recording)", fontsize=11)
save(fig, "noise-roc")

# 2. Precision and recall of noise.
fig, axes = plt.subplots(1, 1 + len(modes), figsize=(4.2 * (1 + len(modes)), 4))
for ax, (title, block) in zip(axes, [("All modes", nz["overall"])] + [(f"{m.capitalize()} search", nz["by_mode"][m]) for m in modes]):
    for k in order:
        v = block.get(k)
        if v:
            ax.plot(v["pr"]["recall"], v["pr"]["precision"], color=color(k), lw=2, label=f"{label(k)} (AP {v['ap']:.3f})")
    ax.set_xlabel("share of noise found (recall)")
    ax.set_ylabel("share of what is dropped that is noise")
    ax.set_ylim(0, 1.02)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="lower left")
fig.suptitle("Precision and recall of the noise probability (test recording, its own mix of noise)", fontsize=11)
save(fig, "noise-pr")

# 3. By kind of noise: true detections lost when 99 % of that kind is dropped.
kinds = sorted(nz["by_kind"])
if kinds:
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.55 * len(kinds) * 1.6 + 1.6))
    for ax, qi, q in ((axes[0], 0, "90 %"), (axes[1], 1, "99 %")):
        for j, k in enumerate(order):
            ys, xs = [], []
            for i, kd in enumerate(kinds):
                v = nz["by_kind"][kd].get(k)
                if v and v["ops"][qi]:
                    ys.append(i + (j - (len(order) - 1) / 2) * 0.12)
                    xs.append(max(v["ops"][qi]["lost"], 1e-5))
            ax.scatter(xs, ys, color=color(k), s=30, label=label(k), zorder=3, edgecolor="white", linewidth=0.8)
        ax.set_yticks(range(len(kinds)), [f"{kd}\n({nz['by_kind'][kd][order[0]]['n_noise']:,})" if nz["by_kind"][kd].get(order[0]) else kd for kd in kinds])
        ax.set_xscale("log")
        ax.set_xlim(8e-6, 1.2)
        ax.set_xlabel(f"share of true detections lost when {q} of this noise is dropped")
        ax.invert_yaxis()
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("By kind of noise (test recording; 1e-5 means none lost)", fontsize=11)
    save(fig, "noise-kinds")

# 4. Operating points, with thresholds from the training recording.
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
w = 0.8 / len(order)
for j, k in enumerate(order):
    v = nz["overall"].get(k)
    if not v:
        continue
    xs = np.arange(3) + (j - (len(order) - 1) / 2) * w
    lost = [max(o["lost"], 1e-5) if o else np.nan for o in v["ops"]]
    axes[0].bar(xs, lost, w * 0.92, color=color(k), label=label(k))
    h = nz["honest"].get(k, [])
    if h:
        axes[1].bar(xs[: len(h)], [max(o["lost"], 1e-5) for o in h], w * 0.92, color=color(k), label=label(k))
        for x, o in zip(xs, h):
            axes[1].text(x, max(o["lost"], 1e-5) * 1.15, f"{o['dropped']:.1%}", ha="center", va="bottom", fontsize=6, rotation=90)
for ax, t in ((axes[0], "Threshold set on the test itself"), (axes[1], "Threshold set on the training recording\n(label: noise dropped on the test)")):
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 1.5)
    ax.set_xticks(range(3), ["90 % of noise", "99 %", "99.9 %"])
    ax.set_ylabel("share of true detections lost")
    ax.set_title(t, fontsize=10)
axes[0].legend(fontsize=7)
fig.suptitle("Cost of dropping noise before the tracker", fontsize=11)
save(fig, "operating")

# 5. Reliability of the calibrated noise probability.
rel = nz.get("reliability", {})
if rel:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, key, t in ((axes[0], "at_test_mix", "At the test's own mix of noise"), (axes[1], "at_even_odds", "At even odds (as calibrated)")):
        ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--")
        for k, v in rel.items():
            b = v[key]["bins"]
            ax.plot([x["predicted"] for x in b], [x["seen"] for x in b], "o-", color=color(k), lw=2, ms=5, label=f"{label(k)} (ECE {v[key]['ece']:.3f})")
        ax.set_xlabel("predicted probability of noise")
        ax.set_ylabel("share that is noise")
        ax.set_title(t, fontsize=10)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("Is the noise probability a probability? (test recording)", fontsize=11)
    save(fig, "reliability")

# 6. Classes: accuracy by model and mode, and the CNN's confusion.
cl = res["class"]
cm = [k for k in cl["models"] if cl["models"][k]]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
groups = ["all"] + sorted(next(iter(cl["models"].values()))["by_mode"])
w = 0.8 / len(cm)
for ax, key, t in ((axes[0], "top1", "Class right (26 classes)"), (axes[1], "coarse", "Coarse group right (7 groups)")):
    for j, k in enumerate(cm):
        v = cl["models"][k]
        vals = [v[key]] + [v["by_mode"][m][key] for m in groups[1:]]
        xs = np.arange(len(groups)) + (j - (len(cm) - 1) / 2) * w
        ax.bar(xs, vals, w * 0.92, color=color(k), label=label(k))
        for x, y in zip(xs, vals):
            ax.text(x, y + 0.01, f"{y:.2f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(range(len(groups)), [g if g == "all" else f"{g} search" for g in groups])
    ax.set_ylim(0, 1.05)
    ax.set_title(t, fontsize=10)
axes[0].legend(fontsize=7, loc="upper left")
fig.suptitle("Class from one look (test recording, true detections)", fontsize=11)
save(fig, "class")

k0 = cm[0]
v = cl["models"][k0]
names = cl["names"]
C = np.array(v["confusion"])
fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), gridspec_kw={"width_ratios": [2.2, 1]})
ax = axes[0]
im = ax.imshow(C, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
ax.set_yticks(range(len(names)), [f"{n} ({s:,})" for n, s in zip(names, v["support"])], fontsize=7)
ax.set_xlabel("said")
ax.set_ylabel("true (looks)")
ax.grid(False)
ax.set_title(f"{label(k0)}: share of each true class", fontsize=10)
ax = axes[1]
cc = np.array(v["coarse_confusion"])
ax.imshow(cc, cmap="Blues", vmin=0, vmax=1)
cn = v["coarse_names"]
ax.set_xticks(range(len(cn)), cn, rotation=90, fontsize=8)
ax.set_yticks(range(len(cn)), cn, fontsize=8)
for i in range(len(cn)):
    for j in range(len(cn)):
        if cc[i, j] >= 0.01:
            ax.text(j, i, f"{cc[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if cc[i, j] > 0.5 else "#191919")
ax.grid(False)
ax.set_title("Coarse groups", fontsize=10)
fig.colorbar(im, ax=axes, shrink=0.6, label="share of the row")
fig.savefig(os.path.join(dst, f"{prefix}-confusion.png"), dpi=130, bbox_inches="tight")
plt.close(fig)

# 7. Length by aspect, and how well its sigma covers the error.
L = res["length"]["models"]
show = [k for k in L if "sigma 5)" not in k and "sigma 45)" not in k]
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
styles = {}
for k in show:
    styles[k] = "-" if "(" not in k else ("--" if "sigma" in k else ":")
for k in show:
    b = L[k]["by_aspect"]
    if not b:
        continue
    x = [(o["lo"] + o["hi"]) / 2 for o in b]
    axes[0].plot(x, [np.expm1(o["median_abs"]) for o in b], styles[k], color=color(k), lw=2, marker="o", ms=4, label=label(k))
    axes[1].plot(x, [np.expm1(o["sigma"]) for o in b], styles[k], color=color(k), lw=2, marker="o", ms=4, label=label(k))
    axes[2].plot(x, [o["cover1"] for o in b], styles[k], color=color(k), lw=2, marker="o", ms=4, label=label(k))
axes[2].axhline(0.683, color=GREY, lw=1, ls="--")
axes[2].text(1, 0.69, "68 %: a true 1 sigma", fontsize=7, color=GREY)
axes[0].set_ylabel("median error of the length (share)")
axes[1].set_ylabel("median sigma given (share)")
axes[2].set_ylabel("share within 1 sigma")
axes[2].set_ylim(0, 1)
for ax in axes:
    ax.set_xlabel("true aspect, degrees (0 end on, 90 broadside)")
axes[0].legend(fontsize=7)
fig.suptitle("Length from one look, by aspect (test recording, true detections)", fontsize=11)
save(fig, "length")

# 8. Embedding: same entity against another of its class, by change of aspect and satellite.
E = res["embed"]["models"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, sat, t in ((axes[0], False, "Same satellite"), (axes[1], True, "Another satellite")):
    for k in E:
        b = [o for o in E[k]["bins"] if o["other_satellite"] == sat]
        if not b:
            continue
        x = [(o["lo"] + min(o["hi"], 180)) / 2 for o in b]
        ax.plot(x, [o["auc"] for o in b], "-o", color=color(k), lw=2, ms=4, label=f"{label(k)} ({E[k]['overall']['auc']:.2f} overall)")
    ax.axhline(0.5, color=GREY, lw=1, ls="--")
    ax.set_xlabel("difference of true aspect between the two looks, degrees")
    ax.set_title(t, fontsize=10)
axes[0].set_ylabel("AUC: same entity against another of its class")
axes[0].set_ylim(0.4, 1.0)
axes[1].legend(fontsize=7, loc="upper right")
fig.suptitle("Can two looks tell whether they saw the same entity? (test recording)", fontsize=11)
save(fig, "embed")
print("plots in", dst)
