#!/usr/bin/env python3
"""Fits the length model of internal/hrr (models/length.json) on a dump of the base recording.

    scripts/hotpath/fit_length.py --dump /home/user/data/hrr/s3 --out internal/hrr/models/length.json

For each search mode: the shares W/L and H/L of the targets of its own domain, and the share of the true extent along
the line of sight P that the measured extent holds, as Seen(SNR) times Facing(aspect) (medians, fitted in turn), with
the spread about it by SNR (half the distance between the 16th and 84th percentiles). P comes from the truth:
(L|cos a| + W|sin a|) cos g + H sin g.
"""
import argparse
import json
import numpy as np
import pandas as pd

MODES = ["unknown", "ground", "maritime", "air"]
KNOTS = [(0, 20), (20, 23), (23, 26), (26, 30), (30, 35), (35, 40), (40, 50), (50, 99)]
ASPECTS = [(0, 10), (10, 25), (25, 40), (40, 55), (55, 70), (70, 80), (80, 90.01)]  # folded to 0..90
FLOOR = {"ground": 0.15, "maritime": 0.6, "air": 0.3}  # half a resolution cell
LEAST = {"ground": 4.0, "maritime": 8.0, "air": 8.0}  # the least P an extent's variance is taken at


def targets(dump):
    names = json.load(open(f"{dump}/feats.json"))["feats"]
    f = pd.DataFrame(np.load(f"{dump}/feats.npy"), columns=names)
    m = pd.read_csv(f"{dump}/meta.csv", low_memory=False)
    d = pd.concat([m, f], axis=1)
    t = d[(d.label_noise == 0) & (d.entities == 1) & d.aspect_true.notna()].copy()
    a, g = np.radians(t.aspect_true), np.radians(t.grazing)
    t["P"] = (t.length * np.abs(np.cos(a)) + t.width * np.abs(np.sin(a))) * np.cos(g) + t.height * np.abs(np.sin(g))
    t["r"] = t.extent_m / t.P
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = targets(a.dump)
    shapes = []
    for mode in MODES:
        u = t[t["mode"] == (mode if mode != "unknown" else "ground")]
        own = u[u.domain == (mode if mode != "unknown" else "ground")]
        wl, hl = own.width / own.length, own.height / own.length
        u = u.assign(a90=np.where(u.aspect_true > 90, 180 - u.aspect_true, u.aspect_true))
        snr = [float(u[(u.snr > lo) & (u.snr <= hi)].snr.median()) for lo, hi in KNOTS if ((u.snr > lo) & (u.snr <= hi)).sum() >= 200]
        asp = [float(u[(u.a90 >= lo) & (u.a90 < hi)].a90.median()) for lo, hi in ASPECTS]
        facing = np.ones(len(asp))
        for _ in range(3):  # Seen over SNR with the aspect's share taken out, then that share again
            fa = np.interp(u.a90, asp, facing)
            seen = [max(0.05, float((u.r / fa)[(u.snr > lo) & (u.snr <= hi)].median())) for lo, hi in KNOTS
                    if ((u.snr > lo) & (u.snr <= hi)).sum() >= 200]
            se = np.interp(u.snr, snr, seen)
            facing = np.array([float((u.r / se)[(u.a90 >= lo) & (u.a90 < hi)].median()) for lo, hi in ASPECTS])
        fa, se = np.interp(u.a90, asp, facing), np.interp(u.snr, snr, seen)
        res = u.r - se * fa
        spread = []
        for lo, hi in KNOTS:
            k = (u.snr > lo) & (u.snr <= hi)
            if k.sum() >= 200:
                q16, q84 = res[k].quantile([0.16, 0.84])
                spread.append(round(float((q84 - q16) / 2), 4))
        name = mode if mode != "unknown" else "ground"
        # The spread of the shares is the larger of that over looks and that over classes, as a few common
        # classes make most looks.
        # Classes count if most of their looks are of the mode's domain: aircraft that taxi are not vehicles.
        home = t.groupby("class").domain.agg(lambda x: x.value_counts().index[0])
        mine = own[own["class"].map(home) == own.domain]
        by = mine.assign(wl=wl, hl=hl).groupby("class")[["wl", "hl"]].mean()
        shapes.append({"Width": round(float(wl.median()), 3), "WidthSD": round(float(max(wl.std(), by.wl.std())), 3),
                       "Height": round(float(hl.median()), 3), "HeightSD": round(float(max(hl.std(), by.hl.std())), 3),
                       "SNR": [round(x, 2) for x in snr], "Seen": [round(x, 4) for x in seen], "Spread": spread,
                       "Aspect": [round(x, 1) for x in asp], "Facing": [round(float(x), 4) for x in facing],
                       "Floor": FLOOR[name], "Least": LEAST[name]})
        print(mode, len(u), shapes[-1])
    json.dump({"Shapes": shapes, "Fitted": f"fit_length.py on {a.dump}, {len(t)} looks of one entity with a known aspect"},
              open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
