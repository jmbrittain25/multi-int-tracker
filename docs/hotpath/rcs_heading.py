#!/usr/bin/env python3
"""Aspect and heading from one look, for a track that knows its length (RCS.md).

With a known length L, the HRR extent of one look says |cos a| of the aspect a,
through the box model of internal/hrr (models/length.json): the extent is on
average Seen(SNR) * Facing(a) * ((|cos a| + W |sin a|) cos g + H sin g) * L.
That leaves four aspects (a, 180 - a, and the mirror on the other side). The
sign of the range rate says if the target comes nearer (bow towards the radar,
a < 90) or goes away, which leaves two headings, one either side of the line of
sight; with them, the speed is |range rate| / (|cos a| cos g).

    python3 docs/hotpath/rcs_heading.py looks-s7.csv.gz internal/hrr/models/length.json out.json
"""
import json
import sys

import numpy as np
import pandas as pd


def table(k, t, x):
    return np.interp(x, k, t)


def main():
    looks, model, out = sys.argv[1:4]
    m = json.load(open(model))["Shapes"]
    d = pd.read_csv(looks)
    d = d[(d.n_entities == 1) & (d.speed > 1) & d.h_extent.notna()].copy()
    kinds = {"ground": 1, "maritime": 2, "air": 3}
    grid = np.linspace(0, 90, 181)
    res = {}
    for kind, k in kinds.items():
        g = d[d.kind == kind]
        if len(g) == 0:
            continue
        s = m[k]
        cg, sg = np.cos(np.deg2rad(g.grazing.to_numpy())), np.abs(np.sin(np.deg2rad(g.grazing.to_numpy())))
        seen = table(s["SNR"], s["Seen"], g.snr.to_numpy())
        facing = np.interp(grid, s["Aspect"], s["Facing"])
        ca, sa = np.abs(np.cos(np.deg2rad(grid))), np.sin(np.deg2rad(grid))
        out_k = {}
        for err in (0.0, 0.15, 0.3):  # error of the known length, as a share
            rng = np.random.default_rng(1)
            L = g.length.to_numpy() * np.exp(err * rng.standard_normal(len(g)))
            # expected extent for each look (rows) and aspect (columns)
            proj = (ca[None, :] + s["Width"] * sa[None, :]) * cg[:, None] + s["Height"] * sg[:, None]
            e = seen[:, None] * facing[None, :] * proj * L[:, None]
            sd = np.sqrt(s["Floor"] ** 2 + (table(s["SNR"], s["Spread"], g.snr.to_numpy())[:, None] * proj * L[:, None]) ** 2)
            ll = -0.5 * ((g.h_extent.to_numpy()[:, None] - e) / sd) ** 2 - np.log(sd)
            est = grid[np.argmax(ll, 1)]  # folded aspect, 0 to 90
            true = np.minimum(g.aspect.to_numpy(), 180 - g.aspect.to_numpy())
            ferr = np.abs(est - true)
            # Front or back from the sign of the range rate.
            a = np.where(g.range_rate.to_numpy() < 0, est, 180 - est)
            front_ok = (g.range_rate.to_numpy() < 0) == (g.aspect.to_numpy() < 90)
            hd = []
            for side in (-1, 1):
                h = (g.bearing.to_numpy() - side * a) % 360
                x = np.abs(h - g.heading.to_numpy()) % 360
                hd.append(np.minimum(x, 360 - x))
            herr = np.minimum(hd[0], hd[1])
            speed = np.abs(g.range_rate.to_numpy()) / np.maximum(np.abs(np.cos(np.deg2rad(a))) * cg, 0.05)
            serr = np.abs(speed / g.speed.to_numpy() - 1)
            # Range rate alone: the heading is wherever the speed towards the radar
            # fits, for a target of its class's usual speed; here only the share of
            # looks whose front or back it tells.
            q = lambda x: [float(v) for v in np.nanquantile(x, [0.25, 0.5, 0.75, 0.9])]
            by = pd.cut(true, [0, 15, 30, 45, 60, 75, 90.01], include_lowest=True)
            out_k[f"length_error_{err}"] = {
                "n": int(len(g)), "folded_aspect_error_q": q(ferr), "front_back_right": float(front_ok.mean()),
                "heading_error_q": q(herr), "heading_within_20": float((herr < 20).mean()),
                "speed_error_q": q(serr),
                "folded_error_median_by_true": {str(c): float(np.median(ferr[by == c])) for c in by.categories},
                "heading_within_20_by_true": {str(c): float((herr[by == c] < 20).mean()) for c in by.categories},
            }
        res[kind] = out_k
    json.dump(res, open(out, "w"), indent=1)
    for kind, r in res.items():
        x = r["length_error_0.0"]
        print(kind, x["n"], "folded aspect error median %.1f, front/back right %.2f, heading error median %.1f, within 20 deg %.2f" % (
            x["folded_aspect_error_q"][1], x["front_back_right"], x["heading_error_q"][1], x["heading_within_20"]))


if __name__ == "__main__":
    main()
