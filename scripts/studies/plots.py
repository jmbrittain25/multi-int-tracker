#!/usr/bin/env python3
"""Draws the figures of docs/studies from the results of robustness.py and
revisit.py, and prints the tables of the report.

    scripts/studies/plots.py --robustness docs/studies/results/robustness \\
        --revisit docs/studies/results/revisit --revisit-check docs/studies/results/revisit-30m \\
        --out docs/studies/plots
"""

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

# A palette checked for colour blindness, in its fixed order, and text inks.
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
DOMAINS = (("ground", "Ground", BLUE), ("maritime", "Sea", ORANGE), ("air", "Air", AQUA))
TRUSTED = ("mti position", "self_reports position", "self_reports identity", "self_reports class",
           "classification class", "signals class")
KINDS = (("false_position", "False positions"), ("copied_id", "Copied addresses"),
         ("id_change", "Changed addresses"), ("false_type", "False types"))

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "text.color": INK,
    "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 160, "savefig.bbox": "tight",
})


def load(folder):
    out = {}
    for p in glob.glob(os.path.join(folder, "*.json")):
        name = os.path.basename(p)[:-5]
        if name == "scenarios":
            continue
        with open(p) as f:
            out[name] = json.load(f)
    return out


def get(results, name, trust):
    return results.get(f"{name}-{'trust' if trust else 'notrust'}")


def lies_figure(results, out):
    """Share of liars found and share of findings right, per kind and level."""
    levels = (("05", "5% of\nreporters"), ("20", "20% of\nreporters"))
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.8), sharey=True)
    for ax, (kind, title), short in zip(axes, KINDS, ("fp", "ci", "ic", "ft")):
        found, right = [], []
        for level, _ in levels:
            r = get(results, short + level, True)
            s = (r or {}).get("Checks", {}).get("Kinds", {}).get(kind)
            found.append(s["Found"] / s["Liars"] if s and s["Liars"] else None)
            right.append(s["Right"] / s["Findings"] if s and s["Findings"] else None)
        x = range(len(levels))
        ax.bar([i - 0.19 for i in x], [v or 0 for v in found], 0.34, color=BLUE, label="liars found")
        ax.bar([i + 0.19 for i in x], [v or 0 for v in right], 0.34, color=AQUA, label="findings that are right")
        for i, (a, b) in enumerate(zip(found, right)):
            for dx, v in ((-0.19, a), (0.19, b)):
                if v is not None:
                    ax.text(i + dx, v + 0.02, f"{v:.0%}", ha="center", va="bottom", fontsize=8, color=SOFT)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(list(x), [l for _, l in levels], fontsize=8)
        ax.set_ylim(0, 1.15)
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.savefig(os.path.join(out, "lies.png"))
    plt.close(fig)


def shares_figure(results, out):
    """Fused identity quality as the share of liars of all four kinds grows."""
    xs = [0, 1, 5, 20]
    names = ["clean", "all01", "all05", "all20"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.1))
    for ax, key, title in zip(axes, ("F1", "Purity"), ("Identity F1", "Purity")):
        for trust, color, label in ((True, BLUE, "with trust"), (False, GREY, "without")):
            ys = [get(results, n, trust)["Fused"][key] if get(results, n, trust) else None for n in names]
            ax.plot(range(len(xs)), ys, color=color, lw=2, marker="o", ms=6, label=label, mec="white", mew=1.5)
        ys = [get(results, n, True)["Tracker"][key] if get(results, n, True) else None for n in names]
        ax.plot(range(len(xs)), ys, color=INK, lw=1.5, ls=(0, (5, 4)), label="tracker alone")
        ax.set_xticks(range(len(xs)), [f"{x}%" for x in xs])
        ax.set_xlabel("share of reporters telling each kind of lie")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "shares.png"))
    plt.close(fig)


def missing_figure(results, scenarios, out):
    """Fused F1 when feeds are missing or damaged."""
    names = ["clean", "no-imagery", "no-signals", "gaps", "classifiers", "offsets", "no-reports", "radar-only", "everything"]
    rows = [(scenarios[n]["label"], get(results, n, True), get(results, n, False)) for n in names if get(results, n, True)]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(rows) + 1))
    ys = list(range(len(rows)))[::-1]
    for y, (label, on, without) in zip(ys, rows):
        ax.plot([on["Tracker"]["F1"], on["Fused"]["F1"]], [y, y], color=GRID, lw=3, zorder=1)
        ax.scatter([on["Tracker"]["F1"]], [y], color="white", edgecolor=INK, s=40, zorder=3)
        if without:
            ax.scatter([without["Fused"]["F1"]], [y], color=GREY, s=46, zorder=3, edgecolor="white", linewidth=1.5)
        ax.scatter([on["Fused"]["F1"]], [y], color=BLUE, s=46, zorder=4, edgecolor="white", linewidth=1.5)
        right = max(on["Fused"]["F1"], without["Fused"]["F1"] if without else 0)
        ax.text(right + 0.006, y, f"{on['Fused']['F1']:.3f}", va="center", fontsize=8, color=SOFT)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlabel("identity F1")
    ax.grid(axis="y", visible=False)
    ax.scatter([], [], color="white", edgecolor=INK, s=40, label="tracker alone")
    ax.scatter([], [], color=GREY, s=46, label="fused without trust")
    ax.scatter([], [], color=BLUE, s=46, label="fused with trust")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.12), ncol=3)
    fig.savefig(os.path.join(out, "damage.png"))
    plt.close(fig)


def delay_figure(results, scenarios, out):
    """What was known at the time, and later, as the late feeds get later."""
    names = [("lat-none", "at once", AQUA), ("clean", "as simulated", BLUE), ("lat-x3", "3 times later", ORANGE),
             ("lat-x8", "8 times later", "#6a4ce2"), ("radar-late", "radar 30 to 90 s later", "#ee7fac")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, group, title in zip(axes, ("all", "silent"), ("Everything that moved", "Those that never report")):
        for name, label, color in names:
            r = get(results, name, True)
            if not r or not r.get("Lag"):
                continue
            ys = [k[1]["Near"] for k in r["Lag"][group]]
            xs = list(range(len(ys)))
            ax.plot(xs[:4], ys[:4], color=color, lw=2, marker="o", ms=5, mec="white", mew=1.2, label=label)
        r = get(results, "clean", True)
        if r and r.get("Lag"):
            ys = [k[0]["Near"] for k in r["Lag"][group]]
            ax.plot(range(4), ys[:4], color=INK, lw=1.5, ls=(0, (5, 4)), label="tracker alone")
        ax.set_xticks(range(4), ["now", "10 min", "30 min", "1 h"])
        ax.set_xlabel("how long ago the moment was")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[0].set_ylabel("share of time the place is known")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0), title="late feeds arrive")
    fig.savefig(os.path.join(out, "delays.png"))
    plt.close(fig)


def revisit_figure(revisit, out):
    """Tracking quality against how often the radar looks."""
    runs = sorted(revisit.values(), key=lambda r: r["Every"])
    if not runs:
        return
    xs = [r["Every"] for r in runs]
    panels = [("Covered", "Share of moving time with a track", PercentFormatter(1.0, decimals=0)),
              ("Median", "Position error, median (m)", None),
              ("Breaks", "Changes of track per hour held\n(dotted: back to a track it had)", None),
              ("Swaps", "Tracks gone on to another entity,\nper hour held", None)]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    for ax, (key, title, fmt) in zip(axes.flat, panels):
        for i, (_, label, color) in enumerate(DOMAINS):
            ys = [r["Domains"][i].get(key, 0) for r in runs]
            ax.plot(xs, ys, color=color, lw=2, marker="o", ms=5, mec="white", mew=1.2, label=label)
            if key == "Breaks":
                ax.plot(xs, [r["Domains"][i].get("Flips", 0) for r in runs], color=color, lw=1.2, ls=(0, (1, 2)))
        ax.set_xscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xticks(xs, [f"{x:.0f}" if x < 60 else f"{x / 60:.0f} m" for x in xs])
        ax.minorticks_off()
        if key == "Median":
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        if key == "Covered":
            ax.set_ylim(top=1)
        if fmt:
            ax.yaxis.set_major_formatter(fmt)
        if max(xs) > 60:
            ax.axvspan(85, max(xs) * 1.25, color=GRID, alpha=0.5, lw=0, zorder=0)
    if max(xs) > 60:
        axes[1][1].text((85 * max(xs) * 1.25) ** 0.5, 0.96, "slower than\n1 a minute", transform=axes[1][1].get_xaxis_transform(),
                        ha="center", va="top", fontsize=7.5, color=SOFT)
    for ax in axes[1]:
        ax.set_xlabel("seconds between looks at a place (m: minutes)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "revisit.png"))
    plt.close(fig)


def trust_figure(results, out):
    """What the checks came to believe of self reports as liars of all kinds grow."""
    xs = [0, 1, 5, 20]
    names = ["clean", "all01", "all05", "all20"]
    claims = (("self_reports position", "place", BLUE), ("self_reports identity", "address", ORANGE),
              ("self_reports class", "kind and size", AQUA))
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for key, label, color in claims:
        ys = [(get(results, n, True) or {}).get("Checks", {}).get("Trust", {}).get(key) for n in names]
        ax.plot(range(len(xs)), ys, color=color, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=label)
        if ys[-1] is not None:
            ax.text(len(xs) - 1 + 0.08, ys[-1], label, va="center", fontsize=8, color=SOFT)
    ax.set_xticks(range(len(xs)), [f"{x}%" for x in xs])
    ax.set_xlim(-0.2, len(xs) - 0.2)
    ax.set_xlabel("share of reporters telling each kind of lie")
    ax.set_ylabel("trust learned in self reports")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", visible=False)
    fig.savefig(os.path.join(out, "trust.png"))
    plt.close(fig)


def revisit_table(revisit):
    print("\n| Every | Domain | Entities | Held | Near | Median m | P90 m | Velocity m/s | Tracks each | Changes per h | of them back | Swaps per h | First after s |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(revisit.values(), key=lambda r: r["Every"]):
        for d in r["Domains"]:
            print(f"| {r['Every']:.0f} s | {d['Domain']} | {d['Entities']} | {d['Covered']:.0%} | {d['Near']:.0%} within {d['NearM']:.0f} m | {d['Median']:.0f} | {d['P90']:.0f} | {d['Velocity']:.2f} | {d['Tracks']:.2f} | {d['Breaks']:.2f} | {d.get('Flips', 0):.2f} | {d.get('Swaps', 0):.2f} | {d['First']:.0f} |")
    print("\n| Every | Detections | Tracks | False tracks per h | Detections mixed in |\n|---|---|---|---|---|")
    for r in sorted(revisit.values(), key=lambda r: r["Every"]):
        print(f"| {r['Every']:.0f} s | {r['Detections']} | {r['Tracks']} | {r['False']:.1f} | {r['Mixed']:.1%} |")


def tables(results, scenarios, revisit, check):
    print("\n### Findings\n\n| Scenario | Kind | Liars | Found | Findings | Right | Hours to find |\n|---|---|---|---|---|---|---|")
    for name, s in scenarios.items():
        r = get(results, name, True)
        if not r or "Checks" not in r:
            continue
        for kind, title in KINDS:
            k = r["Checks"]["Kinds"].get(kind)
            if k and (k["Liars"] or k["Findings"]):
                print(f"| {name} | {title.lower()} | {k['Liars']} | {k['Found']} | {k['Findings']} | {k['Right']} | {k['Delay']:.1f} |")
    print("\n### Scores\n\n| Scenario | What was done | Tracker F1 | Fused F1 without trust | with trust | Purity without | with |\n|---|---|---|---|---|---|---|")
    for name, s in scenarios.items():
        on, without = get(results, name, True), get(results, name, False)
        if not on:
            continue
        w = f"{without['Fused']['F1']:.3f}" if without else "–"
        wp = f"{without['Fused']['Purity']:.3f}" if without else "–"
        print(f"| {name} | {s['label']} | {on['Tracker']['F1']:.3f} | {w} | {on['Fused']['F1']:.3f} | {wp} | {on['Fused']['Purity']:.3f} |")
    print("\n### Trust\n\n| Scenario | " + " | ".join(TRUSTED) + " |\n|---|" + "---|" * len(TRUSTED))
    for name in scenarios:
        r = get(results, name, True)
        if not r or "Checks" not in r:
            continue
        t = r["Checks"]["Trust"]
        print(f"| {name} | " + " | ".join(f"{t[k]:.3f}" if k in t else "–" for k in TRUSTED) + " |")
    print("\n### Classifiers\n\n| Scenario | Classifier | Says | Estimated right | Truly right | Judged |\n|---|---|---|---|---|---|")
    for name in ("clean", "classifiers", "everything"):
        r = get(results, name, True)
        for k, x in sorted(((r or {}).get("Checks") or {}).get("Classifiers", {}).items()):
            truly = f"{x['Truly']:.2f}" if k.startswith("classification/") else "–"
            print(f"| {name} | {k} | {x['Said']:.2f} | {x['Estimated']:.2f} | {truly} | {x['N']} |")
    print("\n### Offsets\n\n| Scenario | Feed | Sensor | True east, north m | Estimated m | ± m | Judged | Applied |\n|---|---|---|---|---|---|---|---|")
    for name in ("clean", "offsets", "everything"):
        r = get(results, name, True)
        for x in ((r or {}).get("Checks") or {}).get("Offsets") or []:
            if x["Applied"] or x["N"] and (x["TrueEast"] ** 2 + x["TrueNorth"] ** 2) ** 0.5 > 50:
                print(f"| {name} | {x['Feed']} | {x['Sensor']} | {x['TrueEast']:.0f}, {x['TrueNorth']:.0f} | {x['East']:.0f}, {x['North']:.0f} | {x['Sigma']:.0f} | {x['N']} | {'yes' if x['Applied'] else 'no'} |")
    print("\n### Revisit")
    revisit_table(revisit)
    if check:
        print("\n### Revisit, the check")
        revisit_table(check)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robustness", required=True)
    p.add_argument("--revisit", required=True)
    p.add_argument("--revisit-check", help="results of another revisit run, for its table only")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    results = load(a.robustness)
    with open(os.path.join(a.robustness, "scenarios.json")) as f:
        scenarios = json.load(f)
    revisit = load(a.revisit)
    if results:
        lies_figure(results, a.out)
        shares_figure(results, a.out)
        missing_figure(results, scenarios, a.out)
        delay_figure(results, scenarios, a.out)
        trust_figure(results, a.out)
    revisit_figure(revisit, a.out)
    tables(results, scenarios, revisit, load(a.revisit_check) if a.revisit_check else None)


if __name__ == "__main__":
    main()
