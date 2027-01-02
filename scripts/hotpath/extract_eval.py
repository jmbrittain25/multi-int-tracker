#!/usr/bin/env python3
"""Judges the single-look HRR features of internal/hrr on a dump (fusion hrr-dump) and writes one JSON for the plots
of docs/hotpath/extract_plots.py and for docs/hotpath/EXTRACT.md.

    scripts/hotpath/extract_eval.py --dump /home/user/data/hrr/s7 --bench bench.txt --out extract.json

What it measures:
  length      error of the length against the true length, by mode, aspect and size, and how often the stated sigma
              covers the error (share within 1 and 2 sigma; a Gaussian has 0.68 and 0.95); at the true aspect and at
              an aspect 10 degrees off; and whether the length without aspect is a lower bound.
  peaks       scatterer counts against the size of the class.
  noise       how well each feature, the rules and the probability tell noise from targets (area under the ROC) by
              mode and by kind of noise, ROC curves, operating points, and the calibration of the probability.
  rcs         per-look RCS against the entity's own mean, by aspect, and how much RCS and the HRR features change
              between looks of one entity: a few minutes apart by the same sensor, or by another sensor.
  cost        ns per detection from the Go benchmark (go test -bench), if given.
"""
import argparse
import json
import re
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

MODES = ["ground", "maritime", "air"]
ASPECTS = [(0, 15), (15, 30), (30, 45), (45, 60), (60, 75), (75, 90.01)]
GROUPS = {"ends on (0-30)": (0, 30), "oblique (30-60)": (30, 60), "broadside (60-90)": (60, 90.01)}
SCORE_FEATURES = ["extent_m", "spread_m", "min_length_m", "peaks", "all_peaks", "top_share", "fill", "kurtosis",
                  "entropy", "symmetry", "top_snr_db", "peak_to_mean_db", "above_share", "inside", "flatness",
                  "snr", "rcs", "noise_rules", "noise_prob"]


def r(x, n=4):
    if isinstance(x, (list, tuple, np.ndarray)):
        return [r(v, n) for v in x]
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    return round(float(x), n)


def load(dump):
    names = json.load(open(f"{dump}/feats.json"))["feats"]
    d = pd.DataFrame(np.load(f"{dump}/feats.npy"), columns=names)
    m = pd.read_csv(f"{dump}/meta.csv", low_memory=False)
    sc = np.load(f"{dump}/scores.npy")
    lt = np.load(f"{dump}/length_true_aspect.npy")
    d = pd.concat([m, d], axis=1)
    d["noise_rules"], d["noise_prob"] = sc[:, 0], sc[:, 1]
    d["L"], d["Lsd"], d["L10"], d["L10sd"] = lt[:, 0], lt[:, 1], lt[:, 2], lt[:, 3]
    d["snr_low"] = -d.snr  # SNR alone as a score of noise: the lower, the likelier
    d["a90"] = np.where(d.aspect_true > 90, 180 - d.aspect_true, d.aspect_true)
    return d


def cover(err, sd):
    z = np.abs(err / sd)
    z = z[np.isfinite(z)]
    return r((z < 1).mean()), r((z < 2).mean())


def length(d):
    t = d[(d.label_noise == 0) & (d.entities == 1) & d.aspect_true.notna() & d.L.notna()]
    o = {}
    for mode in MODES:
        u = t[t["mode"] == mode]
        res = {"n": int(len(u))}
        for key, L, sd in [("true_aspect", "L", "Lsd"), ("aspect_10deg_off", "L10", "L10sd")]:
            e = u[L] - u.length
            c1, c2 = cover(e, u[sd])
            k = {"in_1sigma": c1, "in_2sigma": c2, "median_abs_rel_error": r((e.abs() / u.length).median()),
                 "median_rel_error": r((e / u.length).median()), "by_aspect": []}
            for lo, hi in ASPECTS:
                b = u[(u.a90 >= lo) & (u.a90 < hi)]
                eb = b[L] - b.length
                c1, c2 = cover(eb, b[sd])
                k["by_aspect"].append({"aspect": [lo, min(hi, 90)], "n": int(len(b)), "in_1sigma": c1, "in_2sigma": c2,
                                       "median_abs_rel_error": r((eb.abs() / b.length).median()),
                                       "median_rel_error": r((eb / b.length).median()),
                                       "median_rel_sigma": r((b[sd] / b.length).median())})
            res[key] = k
        # Error against the true length, by class, in three groups of aspect.
        res["by_class"] = []
        for cls, b in u.groupby("class"):
            if len(b) < 50:
                continue
            row = {"class": cls, "length": r(b.length.mean(), 2), "n": int(len(b)), "groups": {}}
            for g, (lo, hi) in GROUPS.items():
                x = b[(b.a90 >= lo) & (b.a90 < hi)]
                if len(x) < 20:
                    continue
                e = x.L - x.length
                c1, c2 = cover(e, x.Lsd)
                row["groups"][g] = {"n": int(len(x)), "q25": r(e.quantile(0.25), 2), "median": r(e.median(), 2),
                                    "q75": r(e.quantile(0.75), 2), "median_sigma": r(x.Lsd.median(), 2),
                                    "in_1sigma": c1, "in_2sigma": c2}
            res["by_class"].append(row)
        res["by_class"].sort(key=lambda x: x["length"])
        # The length without aspect as a lower bound.
        v = d[(d.label_noise == 0) & (d.entities == 1) & (d["mode"] == mode)]
        res["min_length"] = {"n": int(len(v)), "below_true": r((v.min_length_m <= v.length).mean()),
                             "below_true_plus_2sigma": r((v.min_length_m - 2 * v.min_length_sd_m <= v.length).mean()),
                             "median_share_of_true": r((v.min_length_m / v.length).median())}
        o[mode] = res
    return o


def peaks(d):
    t = d[(d.label_noise == 0) & (d.entities == 1)]
    o = {}
    for mode in MODES:
        rows = []
        for cls, b in t[t["mode"] == mode].groupby("class"):
            if len(b) < 50:
                continue
            rows.append({"class": cls, "length": r(b.length.mean(), 2), "domain": b.domain.mode().iloc[0], "n": int(len(b)),
                         "peaks": r(b.peaks.quantile([0.25, 0.5, 0.75]).tolist(), 2),
                         "all_peaks": r(b.all_peaks.quantile([0.25, 0.5, 0.75]).tolist(), 2),
                         "spacing_m": r(b.spacing_m.median(), 2), "top_share": r(b.top_share.median(), 3)})
        n = d[(d.label_noise == 1) & (d["mode"] == mode)]
        if len(n):
            rows.append({"class": "noise", "length": 0, "domain": "noise", "n": int(len(n)),
                         "peaks": r(n.peaks.quantile([0.25, 0.5, 0.75]).tolist(), 2),
                         "all_peaks": r(n.all_peaks.quantile([0.25, 0.5, 0.75]).tolist(), 2),
                         "spacing_m": r(n.spacing_m.median(), 2), "top_share": r(n.top_share.median(), 3)})
        rows.sort(key=lambda x: x["length"])
        o[mode] = rows
    return o


def auc(y, x):
    ok = np.isfinite(x)
    if ok.sum() < 20 or len(set(y[ok])) < 2:
        return None, None
    a = roc_auc_score(y[ok], x[ok])
    return r(max(a, 1 - a)), "higher" if a >= 0.5 else "lower"


def curve(y, s, points=60):
    fpr, tpr, thr = roc_curve(y, s)
    # Thin it to a few points, spread over the log of the share of targets lost.
    keep = np.unique(np.concatenate([[0, len(fpr) - 1], np.searchsorted(fpr, np.logspace(-5, 0, points))]).clip(0, len(fpr) - 1))
    return {"targets_lost": r(fpr[keep], 6), "noise_dropped": r(tpr[keep], 5), "threshold": r(np.nan_to_num(thr[keep], posinf=1), 5)}


def operating(y, s, losses=(0.001, 0.01, 0.05)):
    o = []
    t, n = np.sort(s[y == 0]), s[y == 1]
    for lost in losses:
        thr = t[int(np.floor((1 - lost) * (len(t) - 1)))]
        o.append({"targets_lost": lost, "threshold": r(thr, 5), "noise_dropped": r((n > thr).mean())})
    return o


def noise(d):
    o = {"features": {}, "roc": {}, "operating": {}, "calibration": {}, "kinds": {}}
    for mode in MODES + ["all"]:
        u = d if mode == "all" else d[d["mode"] == mode]
        y = u.label_noise.to_numpy()
        if y.sum() < 10:
            continue
        o["features"][mode] = {f: dict(zip(["auc", "noise_is"], auc(y, u[f].to_numpy(dtype=float)))) for f in SCORE_FEATURES}
        o["roc"][mode] = {s: curve(y, u[s].to_numpy()) for s in ["noise_rules", "noise_prob", "snr_low"]}
        o["operating"][mode] = {s: operating(y, u[s].to_numpy()) for s in ["noise_rules", "noise_prob", "snr_low"]}
        p = u.noise_prob.to_numpy()
        edges = np.array([0, 0.001, 0.01, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.99, 1.0001])
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            k = (p >= lo) & (p < hi)
            if k.sum() >= 20:
                rows.append({"bin": [r(lo), r(min(hi, 1))], "n": int(k.sum()), "predicted": r(p[k].mean()), "observed": r(y[k].mean())})
        ece = sum(x["n"] * abs(x["predicted"] - x["observed"]) for x in rows) / len(p)
        eps = 1e-6
        o["calibration"][mode] = {"bins": rows, "ece": r(ece, 5), "brier": r(np.mean((p - y) ** 2), 6),
                                  "log_loss": r(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)), 5),
                                  "mean_predicted": r(p.mean()), "noise_share": r(y.mean())}
    # By kind of noise: each kind against all targets of the modes it comes in.
    kinds = d[d.label_noise == 1].noise_kind.fillna("unknown").value_counts()
    for kind, n in kinds.items():
        k = d[(d.label_noise == 1) & (d.noise_kind.fillna("unknown") == kind)]
        modes = k["mode"].value_counts().to_dict()
        u = pd.concat([k, d[(d.label_noise == 0) & d["mode"].isin(modes)]])
        y = u.label_noise.to_numpy()
        o["kinds"][kind] = {"n": int(n), "modes": {m: int(v) for m, v in modes.items()},
                            "auc": {f: auc(y, u[f].to_numpy(dtype=float))[0] for f in SCORE_FEATURES},
                            "roc": {s: curve(y, u[s].to_numpy(), 30) for s in ["noise_rules", "noise_prob", "snr_low"]},
                            "operating": {s: operating(y, u[s].to_numpy()) for s in ["noise_rules", "noise_prob", "snr_low"]}}
    return o


def rcs(d):
    t = d[(d.label_noise == 0) & (d.entities == 1)].copy()
    o = {"by_aspect": {}, "between_looks": {}}
    mean = t.groupby(["entity", "mode"]).rcs.transform("mean")
    t["drcs"] = t.rcs - mean
    for mode in MODES:
        u = t[(t["mode"] == mode) & t.aspect_true.notna()]
        rows = []
        for lo in range(0, 180, 10):
            b = u[(u.aspect_true >= lo) & (u.aspect_true < lo + 10)]
            if len(b) >= 30:
                rows.append({"aspect": lo + 5, "n": int(len(b)), "q10": r(b.drcs.quantile(0.1), 2), "q25": r(b.drcs.quantile(0.25), 2),
                             "median": r(b.drcs.median(), 2), "q75": r(b.drcs.quantile(0.75), 2), "q90": r(b.drcs.quantile(0.9), 2)})
        o["by_aspect"][mode] = {"sd_about_entity_mean_db": r(u.drcs.std(), 3), "rows": rows}
    # Pairs of looks of one entity in one mode: next looks by the same sensor within 5 minutes, and looks by another
    # sensor within 5 minutes. How much each feature changes, against how much it differs between entities.
    feats = ["rcs", "extent_m", "min_length_m", "L", "peaks", "top_share", "kurtosis", "entropy", "peak_to_mean_db"]
    t = t.sort_values("collected")
    pairs = {"same_sensor_5min": [], "other_sensor_5min": []}
    for (ent, mode), g in t.groupby(["entity", "mode"]):
        if len(g) < 2:
            continue
        g = g.iloc[:400]
        tt, ss = g.collected.to_numpy(), g.sensor.to_numpy()
        idx = np.arange(len(g))
        for i in idx[:-1]:
            j = idx[(tt > tt[i] + 1) & (tt < tt[i] + 300)]
            same, other = j[ss[j] == ss[i]], j[ss[j] != ss[i]]
            if len(same):
                pairs["same_sensor_5min"].append((mode, g.index[i], g.index[same[0]]))
            if len(other):
                pairs["other_sensor_5min"].append((mode, g.index[i], g.index[other[0]]))
    for kind, ps in pairs.items():
        o["between_looks"][kind] = {}
        for mode in MODES:
            p = [(a, b) for m, a, b in ps if m == mode]
            if len(p) < 30:
                continue
            a, b = zip(*p)
            a, b = t.loc[list(a)], t.loc[list(b)]
            row = {"pairs": len(p)}
            for f in feats:
                x, y = a[f].to_numpy(dtype=float), b[f].to_numpy(dtype=float)
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() < 30:
                    continue
                between = t[t["mode"] == mode].groupby("entity")[f].mean().std()
                row[f] = {"sd_change": r(np.std(x[ok] - y[ok]) / np.sqrt(2), 3), "sd_between_entities": r(between, 3),
                          "ratio": r(between / max(1e-9, np.std(x[ok] - y[ok]) / np.sqrt(2)), 3)}
            o["between_looks"][kind][mode] = row
    return o


def bench(path):
    o = {}
    for line in open(path):
        m = re.match(r"BenchmarkLook/(\w+)/(\d+)\S*\s+\d+\s+([\d.]+) ns/op", line)
        if m:
            o.setdefault(m.group(1), {})[m.group(2)] = float(m.group(3))
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--bench")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = load(a.dump)
    o = {"dump": a.dump, "n": int(len(d)), "noise": int(d.label_noise.sum()),
         "modes": d["mode"].value_counts().to_dict(), "length": length(d), "peaks": peaks(d), "noise_scores": noise(d), "rcs": rcs(d)}
    if a.bench:
        o["cost_ns"] = bench(a.bench)
    json.dump(o, open(a.out, "w"), indent=1)
    for mode in MODES:
        L = o["length"][mode]["true_aspect"]
        ns = o["noise_scores"]["operating"].get(mode, {})
        print(mode, "length in 1/2 sigma", L["in_1sigma"], L["in_2sigma"], "median |err|/L", L["median_abs_rel_error"],
              "| noise AUC rules", o["noise_scores"]["features"].get(mode, {}).get("noise_rules"),
              "prob", o["noise_scores"]["features"].get(mode, {}).get("noise_prob"))


if __name__ == "__main__":
    main()
