"""Fit the calibrated parts of the classic extractors (internal/hrr/multi) on
seed 3. Nothing here is fit on seed 7.

  rcs LOOKS OUT.json
      RCS by geometry: the spread between looks at one entity in the same
      geometry on different passes (SameSD), between entities of one class
      (OtherSD), and the mean and sd of every class in every geometry.
  models FEATURES_NOISE.npz FEATURES_PAIRS.npz GROUPS NAME OUT.json
      Logistic models of noise (from a run of `fusion multilook -features
      -inject R`) and of same entity (from a run with -features and no
      injection) for extractor NAME (single or classic), merged into OUT.json.
  noise FEATURES_NOISE.npz NAME OUT.json NOTE
      Only the noise model of NAME, from another run, such as one of a recording
      with richer noise (n0.1s3: seed 3 with noise at a tenth of detections).
"""
import json
import sys

import numpy as np

FOLD, GRAZ, BW = 18, 4, 3


def graz_bin(g):
    return np.digitize(g, [10, 20, 35])


def bw_bin(b):
    return np.digitize(b, [220e6, 450e6])


def folded(a):
    a = np.mod(a, 360.0)
    return np.where(a > 180, 360 - a, a)


def rcs(looks, out):
    z = np.load(looks, allow_pickle=False)
    asp = z["est_aspect_deg"].astype(float)
    ok = np.isfinite(asp) & (z["entity"] >= 0) & (z["true_class"] >= 0) & ~z["noise"]
    f = np.minimum(FOLD - 1, (folded(asp) / 10).astype(int))
    cb = f * GRAZ + graz_bin(z["grazing_deg"])
    gb = cb * BW + bw_bin(z["bandwidth_hz"])
    r, ent, cls, pas = z["rcs_dbsm"].astype(float), z["entity"], z["true_class"], z["pass"]
    C = len(z["class_names"])
    table = []
    for c in range(C):
        rows = []
        m = ok & (cls == c)
        for k in range(FOLD * GRAZ):
            v = r[m & (cb == k)]
            rows.append([round(float(v.mean()), 2), round(float(max(v.std(), 1.0)), 2), int(len(v))] if len(v) else [0, 0, 0])
        v = r[m]
        rows.append([round(float(v.mean()), 2), round(float(max(v.std(), 1.0)), 2), int(len(v))] if len(v) else [0, 0, 0])
        table.append(rows)
    rng = np.random.default_rng(3)
    idx = np.flatnonzero(ok)
    # Same entity, same geometry, different passes.
    key = ent[idx].astype(np.int64) * 1000 + gb[idx]
    order = np.argsort(key, kind="stable")
    ks = key[order]
    cuts = np.flatnonzero(np.diff(ks)) + 1
    same = []
    for grp in np.split(idx[order], cuts):
        if len(grp) < 2:
            continue
        for _ in range(min(10, len(grp))):
            a, b = rng.choice(grp, 2, replace=False)
            if pas[a] != pas[b]:
                same.append(r[a] - r[b])
    # Other entities of the same class, same geometry.
    key = cls[idx].astype(np.int64) * 1000 + gb[idx]
    order = np.argsort(key, kind="stable")
    cuts = np.flatnonzero(np.diff(key[order])) + 1
    other = []
    for grp in np.split(idx[order], cuts):
        if len(grp) < 2:
            continue
        for _ in range(min(20, len(grp))):
            a, b = rng.choice(grp, 2, replace=False)
            if ent[a] != ent[b]:
                other.append(r[a] - r[b])
    same, other = np.array(same), np.array(other)

    def robust(d):
        return float(1.4826 * np.median(np.abs(d - np.median(d))))
    o = {"SameSD": round(robust(same), 3), "OtherSD": round(robust(other), 3), "Trust": 0.3, "Classes": table,
         "Fit": f"seed 3 ({looks}): {len(same)} pairs of looks at one entity, {len(other)} at two of one class, same geometry"}
    try:
        old = json.load(open(out))
        o["Trust"] = old.get("Trust", o["Trust"])
    except (OSError, ValueError):
        pass
    json.dump(o, open(out, "w"), separators=(",", ":"))
    print(f"same entity: sd {o['SameSD']} dB over {len(same)} pairs (plain std {same.std():.2f}); "
          f"other entity of the class: sd {o['OtherSD']} dB over {len(other)} (plain std {other.std():.2f})")


def logit(X, y, names, note, C=0.1):
    """Logistic regression on standardised features, L2 of 1/C: today's false
    alarms are separable, and without it the weights grow without end."""
    from sklearn.linear_model import LogisticRegression
    X = np.where(np.isfinite(X), X, 0)
    mu, sc = X.mean(0), X.std(0)
    sc = np.where(sc > 1e-9, sc, 1)
    try:
        m = LogisticRegression(alpha=1 / C, max_iter=2000)
    except TypeError:
        m = LogisticRegression(C=C, max_iter=2000)
    m.fit((X - mu) / sc, y)
    return {"names": names, "mean": mu.round(5).tolist(), "scale": sc.round(5).tolist(),
            "coef": m.coef_[0].round(5).tolist(), "bias": round(float(m.intercept_[0]), 5),
            "prior": round(float(y.mean()), 5), "fit": note}


NOISE_NAMES = {"single": ["peak_snr", "log_inside", "flat", "log_outside", "log_extent_res", "peak_share", "snr"]}
NOISE_NAMES["single_shares"] = NOISE_NAMES["single"]
NOISE_NAMES["classic"] = NOISE_NAMES["single"] + ["extent_z", "profile_corr", "has_profile", "rcs_z", "has_rcs", "log_n"]
PAIR_NAMES = {"single": ["length_agree", "class_overlap", "one"], "single_shares": ["length_agree", "class_overlap", "one"],
              "classic": ["length_agree", "width_agree", "layout_corr", "has_layout", "image_corr", "has_image",
                          "rcs_llr", "rcs_shared", "class_overlap", "log_n", "layout_looks",
                          "match_corr", "has_match", "log_matches"]}


def models(fnoise, fpairs, groups, name, out):
    try:
        o = json.load(open(out))
    except (OSError, ValueError):
        o = {}
    a = np.load(fnoise, allow_pickle=False)
    X, y = a["look_feat"].astype(float), a["look_noise"].astype(bool)
    # One look of each row and kind; rows added to many groups count once each time.
    o["noise_" + name] = logit(X, y, NOISE_NAMES[name], f"seed 3, {len(y)} looks in groups, {int(y.sum())} false alarms, put in groups by the tracker or added to them")
    b = np.load(fpairs, allow_pickle=False)
    g = np.load(groups, allow_pickle=False)
    P, s = b["pair_feat"].astype(float), g["p_same"].astype(bool)
    ok = np.all(np.isfinite(P), axis=1)
    o["same_" + name] = logit(P[ok], s[ok], PAIR_NAMES[name], f"seed 3, {int(ok.sum())} pairs of window groups, {int(s[ok].sum())} the same")
    json.dump(o, open(out, "w"), indent=1)
    for k in ("noise_" + name, "same_" + name):
        print(k, dict(zip(o[k]["names"], o[k]["coef"])), "bias", o[k]["bias"])


def noise(fnoise, name, out, note):
    """Only the noise model of NAME, from another run (say of richer noise)."""
    try:
        o = json.load(open(out))
    except (OSError, ValueError):
        o = {}
    a = np.load(fnoise, allow_pickle=False)
    X, y = a["look_feat"].astype(float), a["look_noise"].astype(bool)
    o["noise_" + name] = logit(X, y, NOISE_NAMES[name], f"{note}: {len(y)} looks in groups, {int(y.sum())} false alarms")
    json.dump(o, open(out, "w"), indent=1)
    print("noise_" + name, dict(zip(o["noise_" + name]["names"], o["noise_" + name]["coef"])), "bias", o["noise_" + name]["bias"])


if __name__ == "__main__":
    if sys.argv[1] == "rcs":
        rcs(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "models":
        models(*sys.argv[2:7])
    elif sys.argv[1] == "noise":
        noise(*sys.argv[2:6])
    else:
        print(__doc__)
