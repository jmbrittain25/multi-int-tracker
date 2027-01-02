#!/usr/bin/env python3
"""Pairs of looks for the study of RCS and length on the hot path (RCS.md).

Reads the looks that `fusion rcs` writes (one line for each detection of an
entity, with its true geometry) and compares pairs of them:

- same: two looks of the same entity, at most 3 hours apart;
- near: looks of two different entities that lie within 5 km and 10 minutes of
  each other, the pairs that a tracker has to tell apart;
- classes: looks of two entities of different classes of the same kind, at a
  similar geometry.

For each feature it writes how the difference grows with time, change of
aspect, change of grazing angle and satellite, and what the difference says as
a log likelihood ratio of same against near. The ratio is learned from one
file (-train, the base run) and applied to another (-test), so that it is not
judged on what it learned from.

    python3 docs/hotpath/rcs_pairs.py -train looks-s3.csv.gz -test looks-s7.csv.gz -o pairs.json
"""
import argparse
import json
import math

import numpy as np
import pandas as pd

FEATURES = {
    # name: (column or function of the looks, unit)
    "rcs": ("rcs", "dB"),
    "extent": ("log_ext", "log"),  # along the line of sight, as the profile shows it
    "length": ("log_len", "log"),  # extent over the share that the line of sight sees at the true course
    "length_fixed": ("log_len_fixed", "log"),  # the same, in a way that cannot go past 1/0.2
    "true_extent": ("log_true_ext", "log"),  # from the truth's box: what a perfect profile would give
    "span_length": ("log_span_len", "log"),  # the stretch around the strongest bin, over the share seen
    "hrr_extent": ("log_h_extent", "log"),  # internal/hrr, along the line of sight
    "hrr_length": ("log_h_length", "log"),  # internal/hrr, at the true aspect
    "hrr_min_length": ("log_h_min_length", "log"),  # internal/hrr, no aspect needed
    "peaks": ("h_peaks", "count"),
    "top_share": ("h_top_share", "share"),
    "entropy": ("h_entropy", "share"),
    "kurtosis": ("log_h_kurtosis", "log"),
    "symmetry": ("h_symmetry", "share"),
}

DT = [0.5, 60, 300, 900, 1800, 3600, 10800]  # seconds
DASPECT = [0, 2, 5, 10, 20, 45, 90, 180.01]  # degrees, folded
DGRAZ = [0, 1, 3, 6, 12, 90]  # degrees


def prepare(path):
    d = pd.read_csv(path)
    d = d[d.n_entities == 1].copy()
    d["log_ext"] = np.log(d.ext)
    d["log_len"] = np.log(d.ext / d.seen)
    # The share seen, held at least at 0.35, as a length from a look near
    # broadside is mostly the width.
    d["log_len_fixed"] = np.log(d.ext / np.maximum(d.seen, 0.35))
    d["log_true_ext"] = np.log(d.true_extent)
    d["log_span_len"] = np.log(d.s_span / d.seen)
    floor = d.res / 2
    d["log_h_extent"] = np.log(np.maximum(d.h_extent, floor))
    d["log_h_length"] = np.log(np.maximum(d.h_length, floor))
    d["log_h_min_length"] = np.log(np.maximum(d.h_min_length, floor))
    d["log_h_kurtosis"] = np.log(d.h_kurtosis)
    d["az360"] = np.where(d.side > 0, d.aspect, 360 - d.aspect)
    d = d.sort_values("t").reset_index(drop=True)
    return d


def fold(a):
    a = np.abs(a) % 360
    return np.minimum(a, 360 - a)


def same_pairs(d, most=10800, cap=40000, seed=1):
    """All pairs of looks of one entity up to most seconds apart, at most cap
    for one entity."""
    rng = np.random.default_rng(seed)
    out = []
    for _, g in d.groupby("entity"):
        t = g.t.to_numpy()
        n = len(t)
        if n < 2:
            continue
        i, j = np.triu_indices(n, 1)
        dt = t[j] - t[i]
        k = (dt <= most) & (dt >= DT[0])
        i, j = i[k], j[k]
        if len(i) > cap:
            s = rng.choice(len(i), cap, replace=False)
            i, j = i[s], j[s]
        idx = g.index.to_numpy()
        out.append(np.stack([idx[i], idx[j]], 1))
    return np.concatenate(out)


def near_pairs(d, km=5, most=600):
    """Pairs of looks of two entities within km and most seconds."""
    lat0 = np.deg2rad(d.lat.mean())
    x = d.lon.to_numpy() * 111.32 * math.cos(lat0)
    y = d.lat.to_numpy() * 110.57
    t = d.t.to_numpy()
    ent = d.entity.to_numpy()
    cell = {}
    cx, cy, ct = np.floor(x / km).astype(int), np.floor(y / km).astype(int), np.floor(t / most).astype(int)
    for k, key in enumerate(zip(cx, cy, ct)):
        cell.setdefault(key, []).append(k)
    out = []
    for (a, b, c), ks in cell.items():
        ks = np.array(ks)
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                for dc in (0, 1):
                    other = cell.get((a + da, b + db, c + dc))
                    if other is None:
                        continue
                    os_ = np.array(other)
                    i, j = np.meshgrid(ks, os_, indexing="ij")
                    i, j = i.ravel(), j.ravel()
                    ok = (ent[i] != ent[j]) & (np.abs(t[j] - t[i]) <= most) & (np.hypot(x[j] - x[i], y[j] - y[i]) <= km)
                    if dc == 0:
                        ok &= i < j
                    else:
                        ok &= t[j] >= t[i]
                    out.append(np.stack([i[ok], j[ok]], 1))
    p = np.concatenate(out) if out else np.zeros((0, 2), int)
    p = np.unique(np.sort(p, 1), axis=0)
    return p


def class_pairs(d, n=400000, seed=2):
    """Random pairs of looks of two classes of the same kind, at a similar
    geometry (aspect within 10 degrees, grazing within 3)."""
    rng = np.random.default_rng(seed)
    out = []
    for _, g in d.groupby("kind"):
        idx = g.index.to_numpy()
        i = rng.choice(idx, n)
        j = rng.choice(idx, n)
        a, b = d.loc[i], d.loc[j]
        ok = (a["class"].to_numpy() != b["class"].to_numpy()) & (fold(a.aspect.to_numpy() - b.aspect.to_numpy()) < 10) & (np.abs(a.grazing.to_numpy() - b.grazing.to_numpy()) < 3)
        out.append(np.stack([i[ok], j[ok]], 1))
    return np.concatenate(out)


def describe(d, p):
    a, b = p[:, 0], p[:, 1]
    q = pd.DataFrame({
        "kind": d.kind.to_numpy()[a],
        "dt": np.abs(d.t.to_numpy()[b] - d.t.to_numpy()[a]),
        "daspect": np.abs(d.aspect.to_numpy()[b] - d.aspect.to_numpy()[a]),
        "dside": fold(d.az360.to_numpy()[b] - d.az360.to_numpy()[a]),
        "dgraz": np.abs(d.grazing.to_numpy()[b] - d.grazing.to_numpy()[a]),
        "samesat": d.sensor.to_numpy()[b] == d.sensor.to_numpy()[a],
        "samemode": d["mode"].to_numpy()[b] == d["mode"].to_numpy()[a],
    })
    for f, (col, _) in FEATURES.items():
        q[f] = d[col].to_numpy()[b] - d[col].to_numpy()[a]
    return q


def stats(x):
    x = x[np.isfinite(x)]
    if len(x) < 20:
        return None
    ax = np.abs(x)
    return {"n": int(len(x)), "sd": float(np.std(x)), "mad": float(1.4826 * np.median(np.abs(x - np.median(x)))),
            "median_abs": float(np.median(ax)), "p90_abs": float(np.quantile(ax, 0.9))}


def binned(q, by, edges, f):
    out = []
    k = np.digitize(q[by].to_numpy(), edges) - 1
    for b in range(len(edges) - 1):
        s = stats(q[f].to_numpy()[k == b])
        if s:
            s["lo"], s["hi"] = edges[b], edges[b + 1]
            out.append(s)
    return out


class Ratio:
    """Log likelihood ratio of same against near, from histograms of |delta|,
    smoothed, with a floor so that no bin says more than it has seen."""

    def __init__(self, same, other, lo, hi, bins=40):
        self.edges = np.linspace(lo, hi, bins + 1)
        h1, _ = np.histogram(np.clip(same, lo, hi - 1e-9), self.edges)
        h0, _ = np.histogram(np.clip(other, lo, hi - 1e-9), self.edges)
        k = np.array([0.25, 0.5, 0.25])
        h1 = np.convolve(h1 + 0.5, k, "same")
        h0 = np.convolve(h0 + 0.5, k, "same")
        self.llr = np.log(h1 / h1.sum()) - np.log(h0 / h0.sum())

    def __call__(self, x):
        k = np.clip(np.digitize(x, self.edges) - 1, 0, len(self.llr) - 1)
        return self.llr[k]


RANGES = {"rcs": (0, 30), "extent": (0, 3), "length": (0, 3), "length_fixed": (0, 3), "true_extent": (0, 3), "span_length": (0, 3),
          "hrr_extent": (0, 3), "hrr_length": (0, 3), "hrr_min_length": (0, 3), "peaks": (0, 30), "top_share": (0, 1),
          "entropy": (0, 1), "kurtosis": (0, 3), "symmetry": (0, 1)}


def geometry_bin(q):
    """Similar geometry: 0 = aspect within 5 deg and grazing within 3 deg,
    1 = aspect within 20 and grazing within 6, 2 = the rest."""
    a, g = q.dside.to_numpy(), q.dgraz.to_numpy()
    return np.where((a < 5) & (g < 3), 0, np.where((a < 20) & (g < 6), 1, 2))


def evidence(train, test, kinds):
    """What each feature tells apart: LLR learned on train, applied to test."""
    out = {}
    for kind in kinds:
        s_tr, n_tr = train["same"], train["near"]
        s_te, n_te = test["same"], test["near"]
        s_tr, n_tr = s_tr[s_tr.kind == kind], n_tr[n_tr.kind == kind]
        s_te, n_te = s_te[s_te.kind == kind], n_te[n_te.kind == kind]
        # The tracker compares with what it has seen lately: same pairs at most
        # 30 minutes apart.
        s_tr, s_te = s_tr[s_tr.dt <= 1800], s_te[s_te.dt <= 1800]
        res = {}
        for f in FEATURES:
            lo, hi = RANGES[f]
            a, b = np.abs(s_tr[f].to_numpy()), np.abs(n_tr[f].to_numpy())
            a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            if len(a) < 100 or len(b) < 100:
                continue
            blind = Ratio(a, b, lo, hi)
            x_s, x_n = np.abs(s_te[f].to_numpy()), np.abs(n_te[f].to_numpy())
            fs, fn = np.isfinite(x_s), np.isfinite(x_n)
            l_s, l_n = blind(x_s[fs]), blind(x_n[fn])
            g_s = geometry_bin(s_te)[fs]
            r = {"blind": summary(l_s, l_n), "blind_by_geometry": [summary(l_s[g_s == k], l_n) for k in range(3)]}
            # Aware of geometry: one ratio for each geometry bin of the same
            # pairs, against near pairs of the same geometry bin.
            gb_tr, gn_tr = geometry_bin(s_tr), geometry_bin(n_tr)
            gn_te = geometry_bin(n_te)[fn]
            aware = []
            for k in range(3):
                aa = np.abs(s_tr[f].to_numpy()[gb_tr == k])
                bb = np.abs(n_tr[f].to_numpy()[gn_tr == k])
                aa, bb = aa[np.isfinite(aa)], bb[np.isfinite(bb)]
                if len(aa) < 50 or len(bb) < 50:
                    aware.append(None)
                    continue
                rk = Ratio(aa, bb, lo, hi)
                aware.append(summary(rk(x_s[fs][g_s == k]), rk(x_n[fn][gn_te == k])))
            r["aware_by_geometry"] = aware
            r["ratio_blind"] = {"edges": blind.edges.tolist(), "llr": blind.llr.tolist()}
            res[f] = r
        out[kind] = res
    return out


def summary(ls, ln):
    if len(ls) < 20 or len(ln) < 20:
        return None
    qs = np.quantile(ls, [0.05, 0.25, 0.5, 0.75, 0.95])
    qn = np.quantile(ln, [0.05, 0.25, 0.5, 0.75, 0.95])
    # AUC of telling same from near by the ratio.
    both = np.concatenate([ls, ln])
    ranks = pd.Series(both).rank().to_numpy()
    auc = (ranks[: len(ls)].sum() - len(ls) * (len(ls) + 1) / 2) / (len(ls) * len(ln))
    return {"n_same": int(len(ls)), "n_near": int(len(ln)), "mean_same": float(ls.mean()), "mean_near": float(ln.mean()),
            "q_same": qs.tolist(), "q_near": qn.tolist(), "wrong_same": float((ls < 0).mean()), "wrong_near": float((ln > 0).mean()), "auc": float(auc)}


def spreads(q, kinds):
    out = {}
    for kind in kinds:
        x = q[q.kind == kind]
        r = {}
        for f in FEATURES:
            r[f] = {
                "all": stats(x[f].to_numpy()),
                "dt": binned(x, "dt", DT, f),
                "daspect": binned(x, "dside", DASPECT, f),
                "dgraz": binned(x, "dgraz", DGRAZ, f),
                "sat": {k: stats(x[f].to_numpy()[x.samesat.to_numpy() == v]) for k, v in (("same", True), ("other", False))},
                # Same satellite and similar geometry, against another satellite.
                "sat_similar": {k: stats(x[f].to_numpy()[(x.samesat.to_numpy() == v) & (x.dside.to_numpy() < 5) & (x.dgraz.to_numpy() < 3)]) for k, v in (("same", True), ("other", False))},
                "aspect_graz": [[(lambda s: s and s["sd"])(stats(x[f].to_numpy()[(np.digitize(x.dside, DASPECT) - 1 == i) & (np.digitize(x.dgraz, DGRAZ) - 1 == j)])) for j in range(len(DGRAZ) - 1)] for i in range(len(DASPECT) - 1)],
            }
        out[kind] = r
    return out


def entity_levels(d, kinds):
    """How far apart entities and classes lie: spread of the mean of each
    entity, within a class and over all of a kind."""
    out = {}
    for kind in kinds:
        g = d[d.kind == kind]
        r = {}
        for f, (col, _) in FEATURES.items():
            e = g.groupby("entity")[col].agg(["mean", "std", "count", "first"])
            e["class"] = g.groupby("entity")["class"].first()
            e = e[e["count"] >= 10]
            within = e.groupby("class")["mean"].std().median()
            r[f] = {"look_sd_within_entity": float(e["std"].median()), "entity_mean_sd_in_class": float(within),
                    "entity_mean_sd_all": float(e["mean"].std()), "class_mean_sd": float(e.groupby("class")["mean"].mean().std())}
        out[kind] = r
    return out


def run(path, seed):
    d = prepare(path)
    same = describe(d, same_pairs(d, seed=seed))
    near = describe(d, near_pairs(d))
    cls = describe(d, class_pairs(d, seed=seed + 1))
    # Each look against the previous look of the same entity.
    d2 = d.sort_values(["entity", "t"])
    prev = d2.index.to_numpy()[:-1]
    nxt = d2.index.to_numpy()[1:]
    ok = d2.entity.to_numpy()[:-1] == d2.entity.to_numpy()[1:]
    consecutive = describe(d, np.stack([prev[ok], nxt[ok]], 1))
    return d, {"same": same, "near": near, "classes": cls, "consecutive": consecutive}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-train", required=True)
    ap.add_argument("-test", required=True)
    ap.add_argument("-o", required=True)
    ap.add_argument("-name", default="")
    a = ap.parse_args()
    kinds = ["maritime", "ground", "air"]
    dtr, tr = run(a.train, 1)
    dte, te = (dtr, tr) if a.test == a.train else run(a.test, 11)
    out = {"name": a.name, "train": a.train, "test": a.test,
           "pairs": {k: int(len(v)) for k, v in te.items()},
           "spread": {k: spreads(te[k], kinds) for k in ("same", "near", "classes", "consecutive")},
           "levels": entity_levels(dte, kinds),
           "evidence": evidence(tr, te, kinds),
           "consecutive_gap": {k: stats(te["consecutive"].dt[te["consecutive"].kind == k].to_numpy()) for k in kinds}}
    with open(a.o, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
