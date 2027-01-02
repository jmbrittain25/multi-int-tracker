"""Evaluate the learned extractors on seed 7 (never used to train or tune),
and write their predictions in the format of scripts/multilook/score.py.

  python3 scripts/multilook/learned_eval.py OUTDIR single.pt set.pt

For each net, OUTDIR/learned-single.npz and OUTDIR/learned.npz hold, for every
group of dev7-groups.npz: the class posterior (ClassLL plus the class prior of
the groups of seed 3), length and width with sigmas, the chance that each look
is noise, and Same for every pair. *-inj1.npz are the same with false alarms
added to every group, one for each look (as `fusion multilook -inject 1`: same
mode, aspect from the course of a look of the group). OUTDIR/sizes.json holds
class and length against the number of looks, from random subsets of truth
groups of 16 looks or more.
"""
import json
import os
import sys

import numpy as np

from learned_common import load, pair_features, summarize
from learned_export import fit_same
from learned_train import load as load_data

LOOKS7 = "/home/user/work/dev7.npz"


def natural_prior():
    """Classes of the truth groups of seed 3."""
    d, g = load_data(3)
    ge = g["g_entity"][g["g_kind"] == 0]
    c = d["entity_class"][ge[ge >= 0]]
    n = np.bincount(c, minlength=26).astype(float) + 0.5
    return n / n.sum()


def inject(d, z, g, rate, seed=1):
    """Sets of rows with false alarms added, and arrays with the added looks."""
    rng = np.random.default_rng(seed)
    gs, rows = g["g_start"], g["g_rows"]
    chips, scal = d["chips"], d["scalars"].copy()
    noise = np.flatnonzero(z["noise"])
    pool = [noise[z["mode"][noise] == m] for m in range(3)]
    bearing, course, sigma = z["bearing_to_radar_deg"].astype(float), z["track_course_deg"].astype(float), z["track_course_sigma_deg"].astype(float)
    add_src, add_sc, sets, orig = [], [], [], []
    base = len(chips)
    for gi in range(len(gs) - 1):
        r = rows[gs[gi]:gs[gi + 1]]
        k = int(rate * len(r) + rng.random())
        m = int(z["mode"][r[0]])
        new = []
        for _ in range(k):
            src = int(rng.choice(pool[m]))
            near = int(rng.choice(r))
            a = np.mod(bearing[src] - course[near] + 720, 360)
            f = np.radians(360 - a if a > 180 else a)
            s = scal[src].copy()
            s[0], s[1], s[2] = np.sin(f), np.cos(f), min(sigma[near], 180) / 90
            add_src.append(src)
            add_sc.append(s)
            new.append(base + len(add_src) - 1)
        sets.append(np.concatenate([r, np.array(new, np.int64)]))
    src = np.array(add_src, np.int64)
    ch = np.concatenate([chips, chips[src]])
    sc = np.concatenate([scal, np.array(add_sc, np.float32).reshape(-1, scal.shape[1])])
    orig = np.concatenate([np.arange(base), src])
    return sets, ch, sc, orig


def predict(net, kind, prior, same, d, z, g, lp_nat, rate=0.0):
    gs, rows = g["g_start"], g["g_rows"]
    if rate > 0:
        sets, chips, scal, orig = inject(d, z, g, rate)
    else:
        sets = [rows[gs[i]:gs[i + 1]] for i in range(len(gs) - 1)]
        chips, scal, orig = d["chips"], d["scalars"], np.arange(len(d["chips"]))
    s = summarize(net, kind, prior, chips, scal, sets)
    G = len(sets)
    post = s["class_ll"] + lp_nat
    post = np.exp(post - post.max(1, keepdims=True))
    post /= post.sum(1, keepdims=True)
    out = {"g_n": np.array([len(x) for x in sets]), "g_class_post": post, "g_class_ll": s["class_ll"],
           "g_length": np.exp(s["logl"]), "g_length_sigma": np.exp(s["logl"]) * np.sqrt(s["logl_var"]),
           "g_width": np.exp(s["logw"]), "g_width_sigma": np.exp(s["logw"]) * np.sqrt(s["logw_var"])}
    R = len(z["t"])
    for k in range(3):
        rn = np.full(R, np.nan)
        for gi in np.flatnonzero(g["g_kind"] == k):
            rn[orig[sets[gi]]] = s["noise"][gi]
        out[f"row_noise_{k}"] = rn
    if rate == 0:
        X = pair_features(kind, s, g["p_a"], g["p_b"], prior)
        out["pair_same"] = X @ np.array(same["w"]) + same["bias"] - same["prior_log_odds"]
        if s["emb"] is not None:
            out["g_embedding"] = s["emb"].astype(np.float32)
    return out, s


def by_size(net, kind, prior, d, z, g, lp_nat, sizes=(1, 2, 4, 8, 16), reps=3, seed=5):
    """Class and length from random subsets of big truth groups, by size."""
    rng = np.random.default_rng(seed)
    gs, rows = g["g_start"], g["g_rows"]
    big = np.flatnonzero((g["g_kind"] == 0) & (np.diff(gs) >= 16) & (g["g_entity"] >= 0))
    ent = g["g_entity"][big]
    cls = z["entity_class"][ent]
    L = z["entity_length_m"][ent]
    W = z["entity_width_m"][ent]
    dom = z["class_domain"][cls]
    res = {}
    for n in sizes:
        sets, idx = [], []
        for _ in range(reps):
            for j, gi in enumerate(big):
                r = rows[gs[gi]:gs[gi + 1]]
                sets.append(np.sort(rng.choice(r, n, replace=False)))
                idx.append(j)
        idx = np.array(idx)
        s = summarize(net, kind, prior, d["chips"], d["scalars"], sets)
        top = np.argmax(s["class_ll"] + lp_nat, 1)
        right = top == cls[idx]
        lerr = np.abs(np.exp(s["logl"]) - L[idx]) / L[idx]
        werr = np.abs(np.exp(s["logw"]) - W[idx]) / W[idx]
        res[n] = {"sets": len(sets), "class_top1": float(right.mean()),
                  "class_top1_by_domain": {nm: float(right[dom[idx] == k].mean()) for k, nm in enumerate(["ground", "maritime", "air"])},
                  "length_rel_err_median": float(np.nanmedian(lerr)), "width_rel_err_median": float(np.nanmedian(werr))}
        print(kind, n, res[n], flush=True)
    return res


def main(outdir, single_pt, set_pt):
    os.makedirs(outdir, exist_ok=True)
    d, g = load_data(7)
    z = np.load(LOOKS7)
    z = {k: z[k] for k in ["t", "noise", "mode", "bearing_to_radar_deg", "track_course_deg", "track_course_sigma_deg",
                           "entity_class", "entity_length_m", "entity_width_m", "class_domain"]}
    lp_nat = np.log(natural_prior())
    sizes = {}
    for name, pt in (("learned-single", single_pt), ("learned", set_pt)):
        net, kind, prior = load(pt)
        same = fit_same(net, kind, prior)
        out, _ = predict(net, kind, prior, same, d, z, g, lp_nat)
        np.savez(f"{outdir}/{name}.npz", **out)
        out, _ = predict(net, kind, prior, same, d, z, g, lp_nat, rate=1.0)
        np.savez(f"{outdir}/{name}-inj1.npz", **out)
        sizes[name] = by_size(net, kind, prior, d, z, g, lp_nat)
    with open(f"{outdir}/sizes.json", "w") as f:
        json.dump(sizes, f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
