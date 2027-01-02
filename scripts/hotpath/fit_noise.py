#!/usr/bin/env python3
"""Fits NoiseProb of internal/hrr (models/noiseprob.json): a logistic regression for each search mode over classical
features of single looks, on a dump of the base recording (fusion hrr-dump).

    scripts/hotpath/fit_noise.py --dump /home/user/data/hrr/s3 --out internal/hrr/models/noiseprob.json

Features are standardised; "log:x" is log(1 + max(0, x)). Only what the profile says goes in: not the detection's SNR
or RCS, as the simulator's noise passes just above the threshold, which would make SNR alone decide and would not hold
for other kinds of noise. The model of a mode with too few noise looks is that of all
modes together.
"""
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

NAMES = ["log:extent_m", "log:all_peaks", "peak_to_mean_db", "top_snr_db", "inside", "flatness", "above_share",
         "log:kurtosis", "symmetry", "top_share", "entropy", "fill", "rules"]
MODES = ["unknown", "ground", "maritime", "air"]


def column(d, name):
    if name.startswith("log:"):
        return np.log1p(np.maximum(0, column(d, name[4:])))
    return d[name].to_numpy(dtype=float)


def frame(dump):
    names = json.load(open(f"{dump}/feats.json"))["feats"]
    d = pd.DataFrame(np.load(f"{dump}/feats.npy"), columns=names)
    m = pd.read_csv(f"{dump}/meta.csv", low_memory=False)
    d["snr_db"], d["rcs_dbsm"] = m.snr, m.rcs
    d["rules"] = np.load(f"{dump}/scores.npy")[:, 0]
    return d, m


def fit(x, y):
    mean, scale = np.nanmean(x, 0), np.nanstd(x, 0) + 1e-9
    fill = mean.copy()
    z = np.where(np.isnan(x), fill, x)
    lr = LogisticRegression(max_iter=2000).fit((z - mean) / scale, y)
    return {"Mean": mean.round(6).tolist(), "Scale": scale.round(6).tolist(), "Fill": fill.round(6).tolist(),
            "Coef": lr.coef_[0].round(6).tolist(), "Intercept": round(float(lr.intercept_[0]), 6),
            "Prior": round(float(y.mean()), 6)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d, m = frame(a.dump)
    x = np.column_stack([column(d, n) for n in NAMES])
    y = m.label_noise.to_numpy()
    every = fit(x, y)
    modes = []
    for mode in MODES:
        k = (m["mode"] == (mode if mode != "unknown" else "ground")).to_numpy()
        modes.append(fit(x[k], y[k]) if y[k].sum() >= 50 else every)
        print(mode, k.sum(), y[k].sum(), dict(zip(NAMES, modes[-1]["Coef"])))
    json.dump({"names": NAMES, "modes": modes, "fitted": f"fit_noise.py on {a.dump}: {len(y)} looks, {y.sum()} noise"},
              open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
