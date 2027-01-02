"""How much RCS, length from HRR and profile shape say about which entity a look
is of, and when looks at one entity can be compared at all.

It answers Justin's point that RCS depends strongly on aspect: pairs of looks of
the same true entity are compared with pairs of looks of other entities, at the
same and at other geometry. Seed 3 sets what is learned (the class's mean RCS
against aspect, the calibration of length); seed 7 is only measured.

  python3 scripts/multilook/rcs_study.py [-data /home/user/work] [-out docs/fusion]

It writes plots to <out>/plots/multilook/ and numbers to
<out>/results/multilook-rcs.json. MULTILOOK-RCS.md says what they mean.
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

DOMAINS = ["ground", "sea", "air"]
SPEED = {0: 40.0, 1: 15.0, 2: 300.0}  # m/s, fastest plausible, as groups.py
GAPS = [4.0, 60.0, 15.0]  # metres without echo within one target, by mode, as the simulator
MOST_BINS = 40  # as fusion.Prepare
HALF = 32  # as fusion.resample
RNG = np.random.default_rng(11)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fold(a):
    """Aspect from the nose, 0 to 180: the side is not told apart."""
    a = np.mod(a, 360.0)
    return np.where(a > 180, 360 - a, a)


def turn(a, b):
    """Smallest angle between two unfolded aspects."""
    return np.abs(np.mod(a - b + 180.0, 360.0) - 180.0)


def go_round(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


# ---------------------------------------------------------------- one look


def extent(p, n, bin_m, mode, rel_db=20.0):
    """Bins that hold the target, as the simulator finds them but with a higher
    floor under the peak (the window's skirt would add bins): metres from first
    to last."""
    top = int(np.argmax(p))
    least = max(4.6 * n, p[top] * 10 ** (-rel_db / 10))
    gain = 1.5 * 1.238
    likely = min(300.0, 2.2 * np.sqrt(max(0.0, p.sum() - len(p) * n) / gain))
    gap = int(np.ceil(max(GAPS[mode], min(60.0, likely / 4)) / bin_m))
    above = np.flatnonzero(p > least)
    if len(above) == 0:
        return 0.0, top, top
    k = np.searchsorted(above, top)
    if k >= len(above) or above[k] != top:
        above = np.sort(np.append(above, top))
        k = np.searchsorted(above, top)
    d = np.diff(above)
    left = np.flatnonzero(d[:k] > gap)
    first = above[left[-1] + 1] if len(left) else above[0]
    right = np.flatnonzero(d[k:] > gap)
    last = above[k + right[0]] if len(right) else above[-1]
    return float(last - first + 1) * bin_m, int(first), int(last)


def prepare(p, n, bin_m):
    """fusion.Prepare: the stretch between the outermost strong bins and some
    around it, at most MOST_BINS bins."""
    strong = np.flatnonzero(p > 6 * n)
    if len(strong) == 0:
        return None
    lo, hi = strong[0], strong[-1]
    pad = 3 + (hi - lo) // 6
    lo, hi = max(0, lo - pad), min(len(p) - 1, hi + pad)
    s = p[lo:hi + 1]
    k = (len(s) + MOST_BINS - 1) // MOST_BINS
    if k > 1:
        m = -(-len(s) // k) * k
        s = np.concatenate([s, np.full(m - len(s), n)]).reshape(-1, k).sum(1)
        bin_m, n = bin_m * k, n * k
    return s, float(bin_m), float(n)


def resample(prep, bin_m):
    """fusion.resample: amplitudes above the noise around the centroid, in steps
    of bin_m, with a sum of squares of one."""
    s, own, n = prep
    clean = np.where(s > 4 * n, s - n, 0.0)
    tot = clean.sum()
    mid = (clean * np.arange(len(clean))).sum() / tot if tot > 0 else len(clean) / 2
    k = go_round((np.arange(len(clean)) - mid) * own / bin_m).astype(int) + HALF
    o = np.zeros(2 * HALF + 1)
    ok = (k >= 0) & (k < len(o))
    np.add.at(o, k[ok], clean[ok])
    return np.sqrt(o / max(o.sum(), 1e-12))


def load(path, cache):
    if os.path.exists(cache):
        D = dict(np.load(cache, allow_pickle=True).items())
        if "fill" in D:
            return D
    log("reading", path)
    z = np.load(path)
    keep = ["t", "sensor", "pass", "mode", "lon", "lat", "snr_db", "rcs_dbsm", "rcs_sigma_db", "grazing_deg",
            "bandwidth_hz", "resolution_m", "bin_m", "noise_dbsm", "entity", "noise", "note", "true_class",
            "true_length_m", "true_width_m", "true_aspect_deg", "track", "track_course_sigma_deg", "est_aspect_deg",
            "class_domain", "entity_class", "entity_length_m", "entity_width_m", "note_names", "class_names",
            "prof_start", "range_rate_mps", "pfa"]
    D = {k: z[k] for k in keep}
    prof, ps = z["profile"], z["prof_start"]
    n = len(D["t"])
    ext = np.zeros(n, np.float32)
    peak_share = np.zeros(n, np.float32)  # strongest bin over all above the noise
    nstrong = np.zeros(n, np.int32)
    fill = np.zeros(n, np.float32)  # share of the chip above the noise
    even = np.zeros(n, np.float32)  # spread of power over the extent, std over mean
    preps = np.empty(n, dtype=object)
    for i in range(n):
        p = 10 ** (prof[ps[i]:ps[i + 1]].astype(np.float64) / 10)
        nz = 10 ** (float(D["noise_dbsm"][i]) / 10)
        b = float(D["bin_m"][i])
        ext[i], first, last = extent(p, nz, b, int(D["mode"][i]))
        clean = np.clip(p - nz, 0, None)
        fill[i] = np.mean(p > 4.6 * nz)
        seg = clean[first:last + 1]
        even[i] = seg.std() / max(seg.mean(), 1e-12) if len(seg) > 1 else 0.0
        peak_share[i] = clean.max() / max(clean.sum(), 1e-12)
        nstrong[i] = int(np.sum(p > 6 * nz))
        preps[i] = prepare(p, nz, b)
    D["extent_m"], D["peak_share"], D["n_strong"], D["prep"] = ext, peak_share, nstrong, preps
    D["fill"], D["even"] = fill, even
    np.savez(cache, **D)
    log("features of", n, "looks")
    return D


def derive(D):
    D["fa_true"] = fold(D["true_aspect_deg"])
    D["fa_est"] = fold(D["est_aspect_deg"])
    D["dom"] = np.where(D["true_class"] >= 0, D["class_domain"][np.maximum(D["true_class"], 0)], -1)
    # Length from the extent along the line of sight, less the resolution.
    e = np.maximum(D["extent_m"] - D["resolution_m"], 0.5)
    for k in ["true", "est"]:
        c = np.abs(np.cos(np.radians(D["fa_" + k])))
        D["len_" + k] = np.where(c > 0.5, e / np.maximum(c, 1e-6), np.nan)
    return D


# ---------------------------------------------------------------- pairs


def entity_pairs(D, rows, cap=150):
    """All pairs of looks of one true entity among rows, at most cap looks each."""
    e = D["entity"][rows]
    order = np.argsort(e, kind="stable")
    rows, e = rows[order], e[order]
    cuts = np.flatnonzero(np.diff(e)) + 1
    A, B = [], []
    for g in np.split(rows, cuts):
        if len(g) > cap:
            g = RNG.choice(g, cap, replace=False)
        i, j = np.triu_indices(len(g), 1)
        A.append(g[i])
        B.append(g[j])
    return np.concatenate(A), np.concatenate(B)


def window_pairs(vals, width):
    """Pairs i<j of sorted vals with vals[j]-vals[i] <= width."""
    n = len(vals)
    hi = np.searchsorted(vals, vals + width, side="right")
    cnt = hi - np.arange(n) - 1
    ia = np.repeat(np.arange(n), cnt)
    off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    return ia, ia + 1 + off


def matched_pairs(D, rows, by, asp, width=20.0, cap=5000):
    """Pairs of looks with the same key (by), folded aspect (asp) within width,
    grazing within 5 degrees. At most cap looks for each key."""
    A, B = [], []
    keys = by[rows]
    for k in np.unique(keys):
        g = rows[keys == k]
        g = g[np.isfinite(D[asp][g])]
        if len(g) > cap:
            g = RNG.choice(g, cap, replace=False)
        g = g[np.argsort(D[asp][g])]
        i, j = window_pairs(D[asp][g], width)
        a, b = g[i], g[j]
        ok = np.abs(D["grazing_deg"][a] - D["grazing_deg"][b]) <= 5
        A.append(a[ok])
        B.append(b[ok])
    return np.concatenate(A), np.concatenate(B)


def plausible(D, a, b, lo=300.0, hi=7200.0):
    """Could be the same entity: apart in time by lo to hi seconds, and near enough
    for the domain's speed."""
    dt = np.abs(D["t"][a] - D["t"][b])
    dx = (D["lon"][a] - D["lon"][b]) * 111e3 * np.cos(np.radians(D["lat"][a]))
    dy = (D["lat"][a] - D["lat"][b]) * 111e3
    v = np.array([SPEED[int(d)] if d >= 0 else 300.0 for d in range(3)])[np.maximum(D["dom"][a], 0)]
    return (dt > lo) & (dt <= hi) & (np.hypot(dx, dy) <= v * dt + 20e3)


DIFFS = {
    "drcs": lambda D, a, b: np.abs(D["rcs_dbsm"][a] - D["rcs_dbsm"][b]),
    "dres": lambda D, a, b: np.abs(D["resid"][a] - D["resid"][b]),
    "dres_t": lambda D, a, b: np.abs(D["resid_t"][a] - D["resid_t"][b]),
    "dat": lambda D, a, b: np.abs(D["fa_true"][a] - D["fa_true"][b]),
    "dae": lambda D, a, b: np.abs(D["fa_est"][a] - D["fa_est"][b]),
    "side": lambda D, a, b: turn(D["true_aspect_deg"][a], D["true_aspect_deg"][b]),
    "dg": lambda D, a, b: np.abs(D["grazing_deg"][a] - D["grazing_deg"][b]),
    "sbw": lambda D, a, b: D["bandwidth_hz"][a] == D["bandwidth_hz"][b],
    "ssen": lambda D, a, b: D["sensor"][a] == D["sensor"][b],
    "spass": lambda D, a, b: D["pass"][a] == D["pass"][b],
    "dt": lambda D, a, b: np.abs(D["t"][a] - D["t"][b]),
    "dlen": lambda D, a, b: np.abs(np.log(D["len_est"][a] / D["len_est"][b])),
    "dext": lambda D, a, b: np.abs(D["extent_m"][a] - D["extent_m"][b]),
}


def diffs(D, a, b, only=None):
    """Differences between the looks of each pair (a[k], b[k])."""
    out = {}
    for k in only or DIFFS:
        v = DIFFS[k](D, a, b)
        out[k] = v if v.dtype == bool else v.astype(np.float32)
    return out


# ---------------------------------------------------------------- alike


class Alike:
    """fusion.Alike for many pairs: each look is resampled once for each bin."""

    def __init__(self, D):
        self.prep, self.cache = D["prep"], {}

    def vec(self, i, b):
        k = (i, b)
        v = self.cache.get(k)
        if v is None:
            v = resample(self.prep[i], b)
            self.cache[k] = v
        return v

    def __call__(self, a, b):
        out = np.zeros(len(a))
        has = np.array([self.prep[i] is not None and self.prep[j] is not None for i, j in zip(a, b)], bool)
        bins = np.array([max(self.prep[i][1], self.prep[j][1]) if h else 0 for i, j, h in zip(a, b, has)])
        for bb in np.unique(bins[has]):
            sel = np.flatnonzero(has & (bins == bb))
            X = np.stack([self.vec(int(a[s]), bb) for s in sel])
            Y = np.stack([self.vec(int(b[s]), bb) for s in sel])
            best = np.zeros(len(sel))
            m = X.shape[1]
            for s in range(-3, 4):
                if s >= 0:
                    c = (X[:, :m - s] * Y[:, s:]).sum(1)
                else:
                    c = (X[:, -s:] * Y[:, :m + s]).sum(1)
                best = np.maximum(best, c)
            out[sel] = best
        if len(self.cache) > 400000:
            self.cache.clear()
        return out


# ---------------------------------------------------------------- measures


ECLASS = None  # class of each entity, set by main
DOMAIN_OF_CLASS = None


def balance(y, strata):
    """Weights that give the negatives the same mix of strata as the positives;
    strata without both are left out. Without this, a score could win by telling
    a ship from a car rather than one ship from another."""
    u, inv = np.unique(strata, return_inverse=True)
    pc = np.bincount(inv[y], minlength=len(u)).astype(float)
    nc = np.bincount(inv[~y], minlength=len(u)).astype(float)
    both = (pc > 0) & (nc > 0)
    w = np.where(y, 1.0, pc[inv] / np.maximum(nc[inv], 1) * nc[both].sum() / max(pc[both].sum(), 1))
    return w * both[inv]


def auc(score, y, cluster=None, strata="class", reps=200, most=150000):
    """ROC AUC with a 90 % bootstrap interval over clusters (entities). cluster
    holds the entity of each pair; with strata "class" or "domain" the negatives
    are weighted to the positives' mix of the entity's class or domain."""
    score, y = np.asarray(score, float), np.asarray(y, bool)
    ok = np.isfinite(score)
    score, y = score[ok], y[ok]
    if cluster is not None:
        cluster = np.asarray(cluster)[ok]
    if len(y) > most:
        s = RNG.choice(len(y), most, replace=False)
        score, y = score[s], y[s]
        cluster = cluster[s] if cluster is not None else None
    w0 = np.ones(len(y))
    if cluster is not None and strata is not None:
        st = ECLASS[cluster]
        if strata == "domain":
            st = DOMAIN_OF_CLASS[st]
        w0 = balance(y, st)
    npos, nneg = int((y & (w0 > 0)).sum()), int((~y & (w0 > 0)).sum())
    if npos < 5 or nneg < 5:
        return dict(auc=None, lo=None, hi=None, pos=npos, neg=nneg)
    a = roc_auc_score(y, score, sample_weight=w0)
    vals = []
    if cluster is not None:
        u, inv = np.unique(cluster, return_inverse=True)
        for _ in range(reps):
            w = w0 * np.bincount(RNG.integers(0, len(u), len(u)), minlength=len(u))[inv]
            if (w[y] > 0).any() and (w[~y] > 0).any():
                vals.append(roc_auc_score(y, score, sample_weight=w))
    lo, hi = (np.percentile(vals, [5, 95]) if vals else (np.nan, np.nan))
    return dict(auc=round(float(a), 3), lo=round(float(lo), 3), hi=round(float(hi), 3), pos=npos, neg=nneg)


def spread(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(n=0)
    q = np.percentile(x, [25, 50, 75, 90])
    return dict(n=int(len(x)), p25=round(float(q[0]), 2), median=round(float(q[1]), 2), p75=round(float(q[2]), 2),
                p90=round(float(q[3]), 2))


def boot_median(x, reps=200):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return (np.nan, np.nan)
    if len(x) > 20000:
        x = RNG.choice(x, 20000, replace=False)
    m = [np.median(RNG.choice(x, len(x))) for _ in range(reps)]
    return tuple(np.percentile(m, [5, 95]))


# ---------------------------------------------------------------- learned on seed 3


def class_curves(D, asp="fa_true", step=5.0):
    """Mean RCS of each class and bandwidth against folded aspect, smoothed."""
    nb = int(180 / step)
    bws = np.array([1.5e8, 3e8, 6e8])
    nc = len(D["class_names"])
    S = np.zeros((nc, 3, nb))
    N = np.zeros((nc, 3, nb))
    ok = (D["true_class"] >= 0) & np.isfinite(D[asp])
    c = D["true_class"][ok]
    w = np.searchsorted(bws, D["bandwidth_hz"][ok])
    k = np.minimum((D[asp][ok] / step).astype(int), nb - 1)
    np.add.at(S, (c, w, k), D["rcs_dbsm"][ok])
    np.add.at(N, (c, w, k), 1)
    # Smooth over neighbouring bins (reflected at 0 and 180) so that thin bins borrow.
    ker = np.array([1, 2, 3, 2, 1], float)
    Sp = np.concatenate([S[..., 2:0:-1], S, S[..., -2:-4:-1]], -1)
    Np = np.concatenate([N[..., 2:0:-1], N, N[..., -2:-4:-1]], -1)
    Ss = sum(ker[i] * Sp[..., i:i + nb] for i in range(5))
    Ns = sum(ker[i] * Np[..., i:i + nb] for i in range(5))
    overall = np.where(N.sum(-1) > 0, S.sum(-1) / np.maximum(N.sum(-1), 1), np.nan)
    curve = np.where(Ns >= 5, Ss / np.maximum(Ns, 1e-9), overall[..., None])
    return dict(curve=curve, step=step, bws=bws, count=N)


def normalise(D, C, asp):
    nb = C["curve"].shape[-1]
    c = np.maximum(D["true_class"], 0)
    w = np.searchsorted(C["bws"], D["bandwidth_hz"])
    a = D[asp]
    k = np.where(np.isfinite(a), np.minimum((np.nan_to_num(a) / C["step"]).astype(int), nb - 1), 0)
    r = D["rcs_dbsm"] - C["curve"][c, np.minimum(w, 2), k]
    return np.where((D["true_class"] >= 0) & np.isfinite(a), r, np.nan)


# ---------------------------------------------------------------- the study


def q1(D, R):
    """How RCS of one entity varies, against what separates entities."""
    real = np.flatnonzero((D["entity"] >= 0) & np.isfinite(D["fa_true"]))
    a, b = entity_pairs(D, real)
    d = diffs(D, a, b)
    log("q1: same-entity pairs", len(a))
    out = {}
    edges = [0, 1, 2, 5, 10, 20, 40, 90, 180]
    base = d["sbw"] & (d["dg"] <= 5)
    for key, lab in [("dat", "true"), ("dae", "est")]:
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = base & (d[key] >= lo) & (d[key] < hi)
            s = spread(d["drcs"][m])
            s["ci"] = [round(float(v), 2) for v in boot_median(d["drcs"][m])]
            rows.append(dict(lo=lo, hi=hi, **s))
        out["vs_aspect_" + lab] = rows
    dom = D["dom"][a]
    for key, lab in [("dat", "true"), ("dae", "est")]:
        out["vs_aspect_" + lab + "_by_domain"] = {
            DOMAINS[k]: [dict(lo=lo, hi=hi, **spread(d["drcs"][base & (dom == k) & (d[key] >= lo) & (d[key] < hi)]))
                         for lo, hi in zip(edges[:-1], edges[1:])] for k in range(3)}
    # Same side against the mirror side at the same folded aspect.
    m = base & (d["dat"] < 5)
    out["same_side"] = spread(d["drcs"][m & (d["side"] < 5)])
    out["mirror_side"] = spread(d["drcs"][m & (d["side"] >= 5)])
    geo = d["sbw"] & (d["dat"] < 5)
    gedges = [0, 1, 2, 5, 10, 20, 90]
    out["vs_grazing"] = [dict(lo=lo, hi=hi, **spread(d["drcs"][geo & (d["dg"] >= lo) & (d["dg"] < hi)]))
                         for lo, hi in zip(gedges[:-1], gedges[1:])]
    near = (d["dat"] < 5) & (d["dg"] <= 5)
    out["same_bw"] = spread(d["drcs"][near & d["sbw"]])
    out["other_bw"] = spread(d["drcs"][near & ~d["sbw"]])
    bw_a, bw_b = D["bandwidth_hz"][a], D["bandwidth_hz"][b]
    out["other_bw_pairs"] = {f"{int(x / 1e6)}-{int(y / 1e6)}": int(np.sum(near & (np.minimum(bw_a, bw_b) == x) & (np.maximum(bw_a, bw_b) == y)))
                             for x, y in [(1.5e8, 3e8), (1.5e8, 6e8), (3e8, 6e8)]}
    full = near & d["sbw"]
    out["same_sensor_same_pass"] = spread(d["drcs"][full & d["spass"]])
    out["same_sensor_other_pass"] = spread(d["drcs"][full & d["ssen"] & ~d["spass"]])
    out["other_sensor"] = spread(d["drcs"][full & ~d["ssen"]])
    tedges = [0, 60, 600, 3600, 10800, 30000]
    out["vs_time"] = [dict(lo=lo, hi=hi, **spread(d["drcs"][full & (d["dt"] >= lo) & (d["dt"] < hi)]))
                      for lo, hi in zip(tedges[:-1], tedges[1:])]
    # By domain, at matched geometry.
    out["matched_by_domain"] = {DOMAINS[k]: spread(d["drcs"][full & (dom == k)]) for k in range(3)}
    # Noise of the measurement: what rcs_sigma_db says.
    out["rcs_sigma_db"] = spread(D["rcs_sigma_db"][real])

    # Other entities at matched geometry: same class, and other classes of the domain.
    key_c = D["true_class"].astype(np.int64) * 10 + np.searchsorted([1.5e8, 3e8, 6e8], D["bandwidth_hz"])
    na, nb_ = matched_pairs(D, real, key_c, "fa_true", width=5.0, cap=4000)
    dn = diffs(D, na, nb_)
    other = D["entity"][na] != D["entity"][nb_]
    out["same_class_matched"] = spread(dn["drcs"][other])
    out["same_class_matched_by_domain"] = {DOMAINS[k]: spread(dn["drcs"][other & (D["dom"][na] == k)]) for k in range(3)}
    key_d = D["dom"].astype(np.int64) * 10 + np.searchsorted([1.5e8, 3e8, 6e8], D["bandwidth_hz"])
    oa, ob = matched_pairs(D, real, key_d, "fa_true", width=5.0, cap=4000)
    do = diffs(D, oa, ob)
    oc = D["true_class"][oa] != D["true_class"][ob]
    out["other_class_matched"] = spread(do["drcs"][oc])
    out["other_class_matched_by_domain"] = {DOMAINS[k]: spread(do["drcs"][oc & (D["dom"][oa] == k)]) for k in range(3)}
    R["q1"] = out
    return dict(a=a, b=b, d=d, na=na[other], nb=nb_[other], dn={k: v[other] for k, v in dn.items()},
                oa=oa[oc], ob=ob[oc], do={k: v[oc] for k, v in do.items()})


def identity_pairs(D, P):
    """Pairs for same against other entity: positives of one entity 5 min to 2 h
    apart, hard negatives of the same class and easy ones of other classes of the
    domain, near enough to be the same."""
    d = P["d"]
    # Only looks with a course from the tracker, as the fusion would have them.
    est = np.isfinite(D["fa_est"])
    pos = (d["dt"] > 300) & (d["dt"] <= 7200) & est[P["a"]] & est[P["b"]]
    pa, pb = P["a"][pos], P["b"][pos]
    real = np.flatnonzero((D["entity"] >= 0) & np.isfinite(D["fa_true"]) & est)
    key_c = D["true_class"].astype(np.int64)
    # Negatives: within each class, random partners in time, then the plausible.
    A, B = [], []
    for k in np.unique(key_c[real]):
        g = real[key_c[real] == k]
        g = g[np.argsort(D["t"][g])]
        t = D["t"][g]
        lo = np.searchsorted(t, t + 300, side="right")
        hi = np.searchsorted(t, t + 7200, side="right")
        cnt = hi - lo
        has = np.flatnonzero(cnt > 0)
        for _ in range(12):
            j = lo[has] + (RNG.random(len(has)) * cnt[has]).astype(int)
            A.append(g[has])
            B.append(g[j])
    na, nb = np.concatenate(A), np.concatenate(B)
    ok = (D["entity"][na] != D["entity"][nb]) & plausible(D, na, nb)
    return pa, pb, na[ok], nb[ok]


def gated(D, a, b, gate, asp="dae"):
    d = diffs(D, a, b)
    if gate is None:
        return np.ones(len(a), bool), d
    return (d[asp] <= gate) & d["sbw"] & (d["dg"] <= 5), d


def q2q3(D, P, R, alike):
    """ROC AUC of same against other entity for RCS, length and shape."""
    pa, pb, na, nb = identity_pairs(D, P)
    # Matched negatives are rare among random ones: add all matched ones of the class.
    real = np.flatnonzero((D["entity"] >= 0) & np.isfinite(D["fa_true"]))
    key_c = D["true_class"].astype(np.int64) * 10 + np.searchsorted([1.5e8, 3e8, 6e8], D["bandwidth_hz"])
    ma, mb = matched_pairs(D, real, key_c, "fa_est", width=20.0, cap=4000)
    ok = (D["entity"][ma] != D["entity"][mb]) & plausible(D, ma, mb)
    ma, mb = ma[ok], mb[ok]
    log("q2: positives", len(pa), "negatives", len(na), "matched negatives", len(ma))
    out = {}
    gates = [None, 20, 10, 5]
    feats = {"rcs": lambda d: -d["drcs"], "rcs_normalised": lambda d: -d["dres"],
             "rcs_normalised_true_aspect": lambda d: -d["dres_t"], "length": lambda d: -d["dlen"]}
    for g in gates:
        gname = "any" if g is None else f"aspect<={g}"
        mp, dp = gated(D, pa, pb, g)
        if g is None:
            mn, dn = gated(D, na, nb, None)
            xa, xb = na, nb
        else:
            mn, dn = gated(D, ma, mb, g)
            xa, xb = ma, mb
        row = {}
        for f, fn in feats.items():
            s = np.concatenate([fn(dp)[mp], fn(dn)[mn]])
            y = np.concatenate([np.ones(mp.sum(), bool), np.zeros(mn.sum(), bool)])
            cl = np.concatenate([D["entity"][pa][mp], D["entity"][xa][mn]])
            row[f] = auc(s, y, cl)
        # Shape: on a sample, as it costs more.
        ip = np.flatnonzero(mp)
        ineg = np.flatnonzero(mn)
        ip = RNG.choice(ip, min(len(ip), 20000), replace=False)
        ineg = RNG.choice(ineg, min(len(ineg), 20000), replace=False)
        sp = alike(pa[ip], pb[ip])
        sn = alike(xa[ineg], xb[ineg])
        row["shape"] = auc(np.concatenate([sp, sn]), np.r_[np.ones(len(sp), bool), np.zeros(len(sn), bool)],
                           np.concatenate([D["entity"][pa][ip], D["entity"][xa][ineg]]))
        row["shape_median_same"], row["shape_median_other"] = round(float(np.median(sp)), 3), round(float(np.median(sn)), 3)
        row["share_of_positives_kept"] = round(float(mp.mean()), 4)
        out[gname] = row
        log("q2", gname, {k: v["auc"] for k, v in row.items() if isinstance(v, dict)})
    # The same with the true aspect, for what a perfect course would give.
    mt, dt_ = gated(D, pa, pb, 10, "dat")
    ma2, mb2 = matched_pairs(D, real, key_c, "fa_true", width=10.0, cap=4000)
    ok = (D["entity"][ma2] != D["entity"][mb2]) & plausible(D, ma2, mb2)
    ma2, mb2 = ma2[ok], mb2[ok]
    mn2, dn2 = gated(D, ma2, mb2, 10, "dat")
    out["true aspect<=10"] = {
        "rcs": auc(np.r_[-dt_["drcs"][mt], -dn2["drcs"][mn2]], np.r_[np.ones(mt.sum(), bool), np.zeros(mn2.sum(), bool)],
                   np.r_[D["entity"][pa][mt], D["entity"][ma2][mn2]]),
        "rcs_normalised_true_aspect": auc(np.r_[-dt_["dres_t"][mt], -dn2["dres_t"][mn2]],
                                          np.r_[np.ones(mt.sum(), bool), np.zeros(mn2.sum(), bool)],
                                          np.r_[D["entity"][pa][mt], D["entity"][ma2][mn2]]),
    }
    # Same side only, true aspect within 5 degrees (no mirror).
    d = diffs(D, pa, pb)
    m = (d["side"] <= 5) & d["sbw"] & (d["dg"] <= 5)
    dm = diffs(D, ma2, mb2)
    mm = (dm["side"] <= 5) & dm["sbw"] & (dm["dg"] <= 5)
    ip = RNG.choice(np.flatnonzero(m), min(m.sum(), 20000), replace=False)
    ineg = RNG.choice(np.flatnonzero(mm), min(mm.sum(), 20000), replace=False)
    sp, sn = alike(pa[ip], pb[ip]), alike(ma2[ineg], mb2[ineg])
    out["same side true aspect<=5"] = {
        "rcs": auc(np.r_[-d["drcs"][m], -dm["drcs"][mm]], np.r_[np.ones(m.sum(), bool), np.zeros(mm.sum(), bool)],
                   np.r_[D["entity"][pa][m], D["entity"][ma2][mm]]),
        "shape": auc(np.r_[sp, sn], np.r_[np.ones(len(sp), bool), np.zeros(len(sn), bool)],
                     np.r_[D["entity"][pa][ip], D["entity"][ma2][ineg]]),
    }
    # By domain at aspect<=10 (tracker's).
    mp, dp = gated(D, pa, pb, 10)
    mn, dn = gated(D, ma, mb, 10)
    bydom = {}
    for k in range(3):
        a1 = mp & (D["dom"][pa] == k)
        b1 = mn & (D["dom"][ma] == k)
        bydom[DOMAINS[k]] = {f: auc(np.r_[fn(dp)[a1], fn(dn)[b1]], np.r_[np.ones(a1.sum(), bool), np.zeros(b1.sum(), bool)],
                                    np.r_[D["entity"][pa][a1], D["entity"][ma][b1]]) for f, fn in feats.items() if f != "rcs_normalised_true_aspect"}
    out["by_domain aspect<=10"] = bydom
    byc = {}
    names = [n.decode() for n in D["class_names"]]
    for c in np.unique(D["true_class"][pa]):
        a1 = mp & (D["true_class"][pa] == c)
        b1 = mn & (D["true_class"][ma] == c)
        if a1.sum() < 200 or b1.sum() < 200:
            continue
        ip = RNG.choice(np.flatnonzero(a1), min(a1.sum(), 3000), replace=False)
        ineg = RNG.choice(np.flatnonzero(b1), min(b1.sum(), 3000), replace=False)
        sp, sn = alike(pa[ip], pb[ip]), alike(ma[ineg], mb[ineg])
        byc[names[c]] = {f: auc(np.r_[fn(dp)[a1], fn(dn)[b1]], np.r_[np.ones(a1.sum(), bool), np.zeros(b1.sum(), bool)],
                                np.r_[D["entity"][pa][a1], D["entity"][ma][b1]], reps=50)["auc"] for f, fn in feats.items() if f in ("rcs", "length")}
        byc[names[c]]["shape"] = auc(np.r_[sp, sn], np.r_[np.ones(len(sp), bool), np.zeros(len(sn), bool)],
                                     np.r_[D["entity"][pa][ip], D["entity"][ma][ineg]], reps=50)["auc"]
        byc[names[c]]["pos"], byc[names[c]]["neg"] = int(a1.sum()), int(b1.sum())
    out["by_class aspect<=10"] = byc
    R["q2_looks"] = out
    return dict(pa=pa, pb=pb, na=na, nb=nb, ma=ma, mb=mb)


def individuality(D, R):
    """Whether an entity keeps its own offset from its class: the mean of each
    entity's first and second half of looks, correlated across entities of a
    class. Near 1, many looks would tell entities of a class apart; near 0, the
    differences are noise."""
    out = {}
    ok = (D["entity"] >= 0) & np.isfinite(D["fa_true"])
    e, t = D["entity"][ok], D["t"][ok]
    feats = {"rcs_less_class_mean_at_aspect": D["resid_t"][ok], "length_from_hrr": np.log(D["len_true"][ok])}
    dom = D["dom"][ok]
    for name, v in feats.items():
        row = {}
        for k in range(3):
            a_, b_, cls = [], [], []
            m = (dom == k) & np.isfinite(v)
            ee, tt, vv = e[m], t[m], v[m]
            for x in np.unique(ee):
                sel = ee == x
                if sel.sum() < 10:
                    continue
                o = np.argsort(tt[sel])
                w = vv[sel][o]
                h = len(w) // 2
                a_.append(np.mean(w[:h]))
                b_.append(np.mean(w[h:]))
                cls.append(ECLASS[x])
            a_, b_, cls = np.array(a_), np.array(b_), np.array(cls)
            # Within each class: less the class's mean of the halves.
            for c in np.unique(cls):
                mc = cls == c
                mu = (a_[mc].mean() + b_[mc].mean()) / 2
                a_[mc] -= mu
                b_[mc] -= mu
            if len(a_) > 10:
                r = np.corrcoef(a_, b_)[0, 1]
                bs = []
                for _ in range(300):
                    i = RNG.integers(0, len(a_), len(a_))
                    bs.append(np.corrcoef(a_[i], b_[i])[0, 1])
                row[DOMAINS[k]] = dict(entities=int(len(a_)), r=round(float(r), 3), lo=round(float(np.percentile(bs, 5)), 3),
                                       hi=round(float(np.percentile(bs, 95)), 3), spread_between=round(float(np.std((a_ + b_) / 2)), 3),
                                       half_difference=round(float(np.std(a_ - b_) / 2), 3))
        out[name] = row
    R["individuality"] = out


def length_scale(D):
    """Median of length from HRR over true length, for each domain (seed 3)."""
    return [float(np.nanmedian((D["len_est"] / D["true_length_m"])[D["dom"] == k])) for k in range(3)]


def length_accuracy(D, R, scale):
    out = {"scale_from_train": [round(v, 3) for v in scale]}
    for k in range(3):
        m = (D["dom"] == k) & np.isfinite(D["len_est"])
        rel = D["len_est"][m] / scale[k] / D["true_length_m"][m] - 1
        mt = (D["dom"] == k) & np.isfinite(D["len_true"])
        relt = D["len_true"][mt] / scale[k] / D["true_length_m"][mt] - 1
        out[DOMAINS[k]] = dict(share_with_length=round(float(m.sum() / max(1, (D["dom"] == k).sum())), 3),
                               rel_err_est=spread(rel), abs_rel_err_est=spread(np.abs(rel)),
                               abs_rel_err_true_aspect=spread(np.abs(relt)))
    R["length_accuracy"] = out


def shape_vs_aspect(D, P, R, alike):
    """How fast Alike falls with the difference of true aspect, same side, same
    bandwidth, grazing within 3 degrees; and at the same aspect with another
    bandwidth."""
    d, a, b = P["d"], P["a"], P["b"]
    L = D["true_length_m"][a]
    edges = [0, 0.5, 1, 2, 3, 5, 8, 12, 20, 40]
    sizes = [(0, 10), (10, 40), (40, 400)]
    base = d["sbw"] & (d["dg"] <= 3)
    out = {}
    for lo_l, hi_l in sizes:
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = np.flatnonzero(base & (L >= lo_l) & (L < hi_l) & (d["side"] >= lo) & (d["side"] < hi))
            if len(m) > 4000:
                m = RNG.choice(m, 4000, replace=False)
            s = alike(a[m], b[m]) if len(m) else np.array([])
            rows.append(dict(lo=lo, hi=hi, **spread(s)))
        out[f"length {lo_l}-{hi_l} m"] = rows
    # Reference: other entities of the class, same side within 5, same bandwidth.
    na, nb = P["na"], P["nb"]
    dn = P["dn"]
    ref = {}
    for lo_l, hi_l in sizes:
        m = np.flatnonzero((dn["side"] < 5) & dn["sbw"] & (dn["dg"] <= 3) & (D["true_length_m"][na] >= lo_l) & (D["true_length_m"][na] < hi_l))
        if len(m) > 4000:
            m = RNG.choice(m, 4000, replace=False)
        ref[f"length {lo_l}-{hi_l} m"] = spread(alike(na[m], nb[m]))
    out["other_entity_same_class"] = ref
    m = np.flatnonzero((d["side"] < 2) & ~d["sbw"] & (d["dg"] <= 3))
    out["same_aspect_other_bandwidth"] = spread(alike(a[m], b[m])) if len(m) else dict(n=0)
    m = np.flatnonzero((d["side"] < 2) & d["sbw"] & (d["dg"] <= 3))
    m = RNG.choice(m, min(len(m), 4000), replace=False)
    out["same_aspect_same_bandwidth"] = spread(alike(a[m], b[m]))
    # RCS against the same fine steps, for comparison.
    out["rcs_fine"] = {f"length {lo_l}-{hi_l} m": [dict(lo=lo, hi=hi, **spread(d["drcs"][base & (L >= lo_l) & (L < hi_l) & (d["side"] >= lo) & (d["side"] < hi)]))
                                                  for lo, hi in zip(edges[:-1], edges[1:])] for lo_l, hi_l in sizes}
    R["q3_shape_vs_aspect"] = out


def groups(D, G, R, alike, gates=(20, 10, 5)):
    """Pairs of window groups: only their pairs of looks at matched geometry."""
    gs, gr = G["g_start"], G["g_rows"]
    pa, pb, same = G["p_a"], G["p_b"], G["p_same"]
    ent = G["g_entity"]
    hard = D["entity_class"][np.maximum(ent[pa], 0)] == D["entity_class"][np.maximum(ent[pb], 0)]
    # Every pair of looks between the two groups.
    na = gs[pa + 1] - gs[pa]
    nb = gs[pb + 1] - gs[pb]
    cap = 20  # looks of a group, at most, spread over its time

    def members(g):
        r = gr[gs[g]:gs[g + 1]]
        if len(r) > cap:
            r = r[np.linspace(0, len(r) - 1, cap).astype(int)]
        return r

    A, B, P = [], [], []
    for k in range(len(pa)):
        ra, rb = members(pa[k]), members(pb[k])
        A.append(np.repeat(ra, len(rb)))
        B.append(np.tile(rb, len(ra)))
        P.append(np.full(len(ra) * len(rb), k, np.int32))
    A, B, P = np.concatenate(A), np.concatenate(B), np.concatenate(P)
    d = diffs(D, A, B, ["drcs", "dae", "sbw", "dg", "side"])
    log("groups: look pairs", len(A), "group pairs", len(pa))
    out = {"pairs": int(len(pa)), "same": int(same.sum()), "hard_negatives": int((hard & ~same).sum()),
           "looks_per_group_median": float(np.median(np.r_[na, nb]))}
    y = same
    cl = ent[pa]
    # Without gating: the difference of the groups' median RCS and length.
    mr = np.array([np.median(D["rcs_dbsm"][gr[gs[g]:gs[g + 1]]]) for g in range(len(gs) - 1)])
    mres = np.array([np.nanmedian(D["resid"][gr[gs[g]:gs[g + 1]]]) if np.isfinite(D["resid"][gr[gs[g]:gs[g + 1]]]).any() else np.nan for g in range(len(gs) - 1)])
    ml = np.array([np.nanmedian(D["len_est"][gr[gs[g]:gs[g + 1]]]) if np.isfinite(D["len_est"][gr[gs[g]:gs[g + 1]]]).any() else np.nan for g in range(len(gs) - 1)])
    res = {}
    kinds = [("all", np.ones(len(pa), bool), "domain"), ("hard", hard, "class")]
    for name, neg, st in kinds:
        keep = same | (neg & ~same)
        res[name] = {"rcs_median": auc(-np.abs(mr[pa] - mr[pb])[keep], y[keep], cl[keep], st),
                     "rcs_less_class_mean_median": auc(-np.abs(mres[pa] - mres[pb])[keep], y[keep], cl[keep], st),
                     "length_median": auc(-np.abs(np.log(ml[pa] / ml[pb]))[keep], y[keep], cl[keep], st)}
    for k in range(3):
        keep = (same | hard) & (G["g_domain"][pa] == k)
        res["hard " + DOMAINS[k]] = {"rcs_median": auc(-np.abs(mr[pa] - mr[pb])[keep], y[keep], cl[keep]),
                                     "length_median": auc(-np.abs(np.log(ml[pa] / ml[pb]))[keep], y[keep], cl[keep])}
    out["ungated"] = res
    # The last gate uses the true aspect (same side), for what a perfect course would give.
    masks = [(f"aspect<={g}", (d["dae"] <= g) & d["sbw"] & (d["dg"] <= 5)) for g in gates]
    masks.append(("true aspect same side<=5", (d["side"] <= 5) & d["sbw"] & (d["dg"] <= 5)))
    for g, m in masks:
        cnt = np.bincount(P[m], minlength=len(pa))
        # Mean absolute difference of RCS over the matched pairs.
        sr = np.bincount(P[m], weights=d["drcs"][m], minlength=len(pa))
        mean_r = np.where(cnt > 0, sr / np.maximum(cnt, 1), np.nan)
        # Shape: the mean likeness over matched pairs (a sample of at most 8 each).
        idx = np.flatnonzero(m)
        order = idx[np.argsort(P[idx], kind="stable")]
        keep_idx = []
        cuts = np.flatnonzero(np.diff(P[order])) + 1
        for chunk in np.split(order, cuts):
            keep_idx.append(chunk[:8])
        keep_idx = np.concatenate(keep_idx) if keep_idx else np.array([], int)
        al = alike(A[keep_idx], B[keep_idx])
        n_al = np.bincount(P[keep_idx], minlength=len(pa))
        best = np.bincount(P[keep_idx], weights=al, minlength=len(pa)) / np.maximum(n_al, 1)
        best[n_al == 0] = np.nan
        row = {"share_with_matched": round(float((cnt > 0).mean()), 3),
               "share_with_matched_same": round(float((cnt[same] > 0).mean()), 3),
               "share_with_matched_other": round(float((cnt[~same] > 0).mean()), 3),
               "matched_looks_median": float(np.median(cnt[cnt > 0])) if (cnt > 0).any() else 0}
        row["share_with_matched_by_domain"] = {DOMAINS[k]: round(float((cnt[G["g_domain"][pa] == k] > 0).mean()), 3) for k in range(3)}
        for name, neg, st in kinds:
            keep = (cnt > 0) & (same | (neg & ~same))
            row[name] = {"rcs": auc(-mean_r[keep], y[keep], cl[keep], st),
                         "shape": auc(best[keep], y[keep], cl[keep], st),
                         "length_median": auc(-np.abs(np.log(ml[pa] / ml[pb]))[keep], y[keep], cl[keep], st)}
        for k in range(3):
            keep = (cnt > 0) & (same | hard) & (G["g_domain"][pa] == k)
            row["hard " + DOMAINS[k]] = {"rcs": auc(-mean_r[keep], y[keep], cl[keep]),
                                         "shape": auc(best[keep], y[keep], cl[keep])}
        out[g] = row
        log("groups", g, row["share_with_matched"], row["all"]["rcs"]["auc"], row["all"]["shape"]["auc"])
    R["q2_groups"] = out


def noise_study(D, R, alike):
    """How noise looks differ from real ones, alone and at matched geometry."""
    nz = np.flatnonzero(D["noise"])
    real = np.flatnonzero(D["entity"] >= 0)
    out = {"noise_looks": int(len(nz)), "real_looks": int(len(real)),
           "notes": {D["note_names"][k].decode(): int(np.sum(D["note"][nz] == k)) for k in np.unique(D["note"][nz])},
           "noise_in_tracks": round(float((D["track"][nz] >= 0).mean()), 3)}
    feats = {"rcs_dbsm": D["rcs_dbsm"], "snr_db": D["snr_db"], "extent_m": D["extent_m"],
             "peak_share": D["peak_share"], "n_strong": D["n_strong"].astype(float)}
    y = np.r_[np.zeros(len(nz), bool), np.ones(len(real), bool)]
    per = {}
    for k, v in feats.items():
        per[k] = dict(noise=spread(v[nz]), real=spread(v[real]))
        a = roc_auc_score(y, np.r_[v[nz], v[real]])
        per[k]["auc_real_vs_noise"] = round(float(max(a, 1 - a)), 3)
    out["single_look"] = per
    # By mode: same bandwidth for both.
    bym = {}
    for m in range(3):
        a1, b1 = nz[D["mode"][nz] == m], real[D["mode"][real] == m]
        if len(a1) < 20:
            continue
        r = {}
        for k, v in feats.items():
            s = roc_auc_score(np.r_[np.zeros(len(a1), bool), np.ones(len(b1), bool)], np.r_[v[a1], v[b1]])
            r[k] = round(float(max(s, 1 - s)), 3)
        bym[["ground", "maritime", "air"][m]] = dict(noise=int(len(a1)), real=int(len(b1)), auc=r)
    out["by_mode"] = bym
    # Shape: noise against real looks near it (same bandwidth, grazing within 5),
    # against real looks of one entity at the same geometry.
    key = np.searchsorted([1.5e8, 3e8, 6e8], D["bandwidth_hz"]).astype(np.int64)
    both = np.r_[nz, RNG.choice(real, min(len(real), 30000), replace=False)]
    g = both[np.argsort(D["grazing_deg"][both])]
    A, B = [], []
    for k in np.unique(key[g]):
        h = g[key[g] == k]
        i, j = window_pairs(D["grazing_deg"][h], 5.0)
        if len(i) > 400000:
            s = RNG.choice(len(i), 400000, replace=False)
            i, j = i[s], j[s]
        A.append(h[i])
        B.append(h[j])
    A, B = np.concatenate(A), np.concatenate(B)
    na_, nb_ = D["noise"][A], D["noise"][B]
    kinds = {"noise-noise": na_ & nb_, "noise-real": na_ ^ nb_}
    sh = {}
    for k, m in kinds.items():
        idx = np.flatnonzero(m)
        idx = RNG.choice(idx, min(len(idx), 8000), replace=False)
        sh[k] = spread(alike(A[idx], B[idx]))
        sh[k + " drcs"] = spread(np.abs(D["rcs_dbsm"][A[idx]] - D["rcs_dbsm"][B[idx]]))
    out["pairs_same_bw_grazing5"] = sh
    R["q4_noise"] = out
    return nz, real


def sides(a, step=10.0):
    """Number of folded aspects at least step apart (greedy from the smallest)."""
    a = np.sort(a[np.isfinite(a)])
    if len(a) == 0:
        return 0
    n, last = 1, a[0]
    for v in a[1:]:
        if v - last >= step:
            n, last = n + 1, v
    return n


def close_pair(a, p, step=10.0):
    """Whether two looks from other passes lie within step of folded aspect."""
    ok = np.isfinite(a)
    a, p = a[ok], p[ok]
    if len(a) < 2:
        return False
    o = np.argsort(a)
    a, p = a[o], p[o]
    i, j = window_pairs(a, step)
    return bool(np.any(p[i] != p[j]))


def coverage(D, G, R):
    """What aspect coverage the data give: per entity, per pass and per window."""
    real = np.flatnonzero((D["entity"] >= 0) & np.isfinite(D["fa_true"]))
    out = {}
    for asp in ["fa_true", "fa_est"]:
        res = {}
        for span, name in [(None, "pass"), (1800, "30 min"), (7200, "2 h"), (1e9, "6 h")]:
            rows = {k: dict(looks=[], sides=[], span=[], close=[], close_any=[], passes=[]) for k in range(3)}
            r = real[np.isfinite(D[asp][real])]
            e = D["entity"][r]
            if span is None:
                key = e.astype(np.int64) * 100000 + D["pass"][r]
            else:
                key = e.astype(np.int64) * 100000 + (D["t"][r] - D["t"].min()) // span
            o = np.argsort(key, kind="stable")
            r, key = r[o], key[o]
            for g in np.split(r, np.flatnonzero(np.diff(key)) + 1):
                k = int(D["dom"][g[0]])
                if k < 0:
                    continue
                a = D[asp][g]
                x = rows[k]
                x["looks"].append(len(g))
                x["sides"].append(sides(a))
                x["span"].append(float(a.max() - a.min()))
                x["close"].append(close_pair(a, D["pass"][g]))
                if len(a) > 1:
                    i, j = window_pairs(np.sort(a), 10.0)
                    x["close_any"].append(len(i) > 0)
                else:
                    x["close_any"].append(False)
                x["passes"].append(len(np.unique(D["pass"][g])))
            res[name] = {DOMAINS[k]: dict(n=len(v["looks"]), looks=spread(v["looks"]), sides=spread(v["sides"]),
                                          span_deg=spread(v["span"]), passes=spread(v["passes"]),
                                          close_other_pass=round(float(np.mean(v["close"])), 3) if v["close"] else None,
                                          close_any=round(float(np.mean(v["close_any"])), 3) if v["close_any"] else None)
                         for k, v in rows.items()}
        out[asp] = res
    # The groups file: tracker's aspect, as the fusion would have it.
    gs, gr = G["g_start"], G["g_rows"]
    gk = {}
    for kind, name in [(1, "pass"), (2, "window")]:
        rows = {k: dict(sides=[], span=[], close=[]) for k in range(3)}
        for g in np.flatnonzero(G["g_kind"] == kind):
            r = gr[gs[g]:gs[g + 1]]
            k = int(G["g_domain"][g])
            a = D["fa_est"][r]
            rows[k]["sides"].append(sides(a))
            rows[k]["span"].append(float(np.nanmax(a) - np.nanmin(a)))
            rows[k]["close"].append(close_pair(a, D["pass"][r]))
        gk[name] = {DOMAINS[k]: dict(n=len(v["sides"]), sides=spread(v["sides"]), span_deg=spread(v["span"]),
                                     close_other_pass=round(float(np.mean(v["close"])), 3) if v["close"] else None)
                    for k, v in rows.items()}
    out["groups_est"] = gk
    # How well the tracker's aspect knows the true one.
    m = (D["entity"] >= 0) & np.isfinite(D["fa_est"]) & np.isfinite(D["fa_true"])
    err = turn(D["est_aspect_deg"][m], D["true_aspect_deg"][m])
    out["aspect_error_deg"] = {DOMAINS[k]: spread(err[D["dom"][m] == k]) for k in range(3)}
    R["q5_coverage"] = out


# ---------------------------------------------------------------- plots


def plots(D, P, R, C3, out):
    os.makedirs(out, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    blue, orange, grey, green, red = "#2b6cb0", "#dd6b20", "#718096", "#2f855a", "#c53030"

    # 1. |ΔRCS| of one entity against the difference of aspect, with the reference of other entities.
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, dom in zip(axs, DOMAINS):
        for key, col, lab in [("vs_aspect_true_by_domain", blue, "same entity, true aspect"), ("vs_aspect_est_by_domain", orange, "same entity, tracker's aspect")]:
            rows = [r for r in R["q1"][key][dom] if r["n"] > 20]
            x = [np.sqrt(r["lo"] * r["hi"]) if r["lo"] > 0 else 0.5 * r["hi"] for r in rows]
            ax.plot(x, [r["median"] for r in rows], "o-", color=col, label=lab)
            ax.fill_between(x, [r["p25"] for r in rows], [r["p75"] for r in rows], color=col, alpha=0.15)
        ax.axhline(R["q1"]["same_class_matched_by_domain"][dom]["median"], color=grey, ls="--", label="other entity, same class, aspect<5°")
        ax.axhline(R["q1"]["other_class_matched_by_domain"][dom]["median"], color=red, ls="--", label="other class, aspect<5°")
        ax.axhline(R["q1"]["rcs_sigma_db"]["median"] * np.sqrt(2) * 0.674, color=green, ls=":", label="from measurement noise alone")
        ax.set_xscale("log")
        ax.set_xlabel("difference of folded aspect (deg)")
        ax.set_title(dom)
    axs[0].set_ylabel("|ΔRCS| (dB), median and 25-75 %")
    axs[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("RCS of one entity against aspect, and other entities at matched geometry (seed 7, same bandwidth, grazing within 5°)", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/rcs-vs-aspect.png", dpi=110)
    plt.close(fig)

    # 2. Other factors at matched aspect.
    q = R["q1"]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.8))
    rows = [r for r in q["vs_grazing"] if r["n"] > 20]
    axs[0].errorbar(range(len(rows)), [r["median"] for r in rows], yerr=[[r["median"] - r["p25"] for r in rows], [r["p75"] - r["median"] for r in rows]], fmt="o", color=blue)
    axs[0].set_xticks(range(len(rows)), [f"{r['lo']}-{r['hi']}" for r in rows])
    axs[0].set_xlabel("difference of grazing (deg)")
    axs[0].set_ylabel("|ΔRCS| (dB)")
    axs[0].set_title("grazing (aspect<5°)")
    rows = [r for r in q["vs_time"] if r["n"] > 20]
    lab = {0: "<1 min", 60: "1-10 min", 600: "10-60 min", 3600: "1-3 h", 10800: ">3 h"}
    axs[1].errorbar(range(len(rows)), [r["median"] for r in rows], yerr=[[r["median"] - r["p25"] for r in rows], [r["p75"] - r["median"] for r in rows]], fmt="o", color=blue)
    axs[1].set_xticks(range(len(rows)), [lab[r["lo"]] for r in rows])
    axs[1].set_title("time between looks (matched)")
    names = [("same_sensor_same_pass", "same pass"), ("same_sensor_other_pass", "same sat.,\nother pass"),
             ("other_sensor", "other sat."), ("other_bw", "other\nbandwidth"), ("same_class_matched", "other entity,\nsame class")]
    rows = [(q[k], n) for k, n in names if q[k]["n"] > 0]
    axs[2].errorbar(range(len(rows)), [r["median"] for r, _ in rows], yerr=[[r["median"] - r["p25"] for r, _ in rows], [r["p75"] - r["median"] for r, _ in rows]], fmt="o", color=blue)
    axs[2].set_xticks(range(len(rows)), [n for _, n in rows], fontsize=8)
    axs[2].set_title("satellite, bandwidth (matched)")
    fig.suptitle("|ΔRCS| of one entity at matched geometry (aspect<5°, grazing<5°), median and 25-75 %, seed 7", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/rcs-factors.png", dpi=110)
    plt.close(fig)

    # 3. AUC by gate.
    g = R["q2_looks"]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    gates = ["any", "aspect<=20", "aspect<=10", "aspect<=5"]
    for f, col, lab in [("rcs", blue, "RCS"), ("rcs_normalised", orange, "RCS less class mean at aspect"),
                        ("length", green, "length from HRR"), ("shape", red, "profile shape (Alike)")]:
        y = [g[k][f]["auc"] for k in gates]
        lo = [g[k][f]["lo"] for k in gates]
        hi = [g[k][f]["hi"] for k in gates]
        ax.errorbar(range(4), y, yerr=[np.array(y) - np.array(lo), np.array(hi) - np.array(y)], fmt="o-", color=col, label=lab, capsize=3)
    ax.axhline(0.5, color=grey, lw=1)
    ax.set_xticks(range(4), ["any geometry", "aspect ≤20°", "aspect ≤10°", "aspect ≤5°"])
    ax.set_ylabel("ROC AUC, same vs other entity of the class")
    ax.set_title("Pairs of looks 5 min-2 h apart against other entities of the class (seed 7)\ngates also need the same bandwidth and grazing within 5°; classes balanced")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}/identity-auc.png", dpi=110)
    plt.close(fig)

    # 4. Shape against aspect.
    s = R["q3_shape_vs_aspect"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    cols = [blue, orange, green]
    for (k, rows), col in zip([(k, v) for k, v in s.items() if k.startswith("length")], cols):
        rows = [r for r in rows if r["n"] > 20]
        x = [(r["lo"] + r["hi"]) / 2 for r in rows]
        axs[0].plot(x, [r["median"] for r in rows], "o-", color=col, label=k)
        axs[0].fill_between(x, [r["p25"] for r in rows], [r["p75"] for r in rows], color=col, alpha=0.12)
        axs[0].axhline(s["other_entity_same_class"][k]["median"], color=col, ls="--", lw=1)
    axs[0].set_xscale("log")
    axs[0].set_xlabel("difference of true aspect, same side (deg)")
    axs[0].set_ylabel("Alike of the two profiles")
    axs[0].set_title("profile shape; dashed: other entity of the class")
    axs[0].legend(fontsize=8)
    for (k, rows), col in zip(s["rcs_fine"].items(), cols):
        rows = [r for r in rows if r["n"] > 20]
        x = [(r["lo"] + r["hi"]) / 2 for r in rows]
        axs[1].plot(x, [r["median"] for r in rows], "o-", color=col, label=k)
    axs[1].set_xscale("log")
    axs[1].set_xlabel("difference of true aspect, same side (deg)")
    axs[1].set_ylabel("|ΔRCS| (dB), median")
    axs[1].set_title("RCS at the same fine steps")
    axs[1].legend(fontsize=8)
    fig.suptitle("Same entity, same bandwidth, grazing within 3° (seed 7)", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/shape-vs-aspect.png", dpi=110)
    plt.close(fig)

    # 5. Noise against real looks.
    nz, real = R["_nz"], R["_real"]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, k, lab, rng in [(axs[0], "rcs_dbsm", "RCS (dBsm)", (-15, 60)), (axs[1], "extent_m", "extent along the line of sight (m)", (0, 80)),
                            (axs[2], "peak_share", "share of power in the strongest bin", (0, 1))]:
        ax.hist(np.clip(D[k][real], *rng), bins=60, range=rng, density=True, color=blue, alpha=0.6, label="real")
        ax.hist(np.clip(D[k][nz], *rng), bins=60, range=rng, density=True, color=red, alpha=0.6, label="noise")
        ax.set_xlabel(lab)
        ax.legend(fontsize=8)
    fig.suptitle("Single looks: noise (today's, about 5 %) against real, seed 7", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/noise-looks.png", dpi=110)
    plt.close(fig)

    # 6. Coverage.
    c = R["q5_coverage"]["fa_true"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    names = ["pass", "30 min", "2 h", "6 h"]
    w = 0.25
    for i, (dom, col) in enumerate(zip(DOMAINS, [blue, orange, green])):
        axs[0].bar(np.arange(4) + (i - 1) * w, [c[n][dom]["sides"]["median"] for n in names], w, color=col, label=dom,
                   yerr=[[c[n][dom]["sides"]["median"] - c[n][dom]["sides"]["p25"] for n in names], [c[n][dom]["sides"]["p75"] - c[n][dom]["sides"]["median"] for n in names]], capsize=2)
        axs[1].bar(np.arange(4) + (i - 1) * w, [c[n][dom]["close_any" if n == "pass" else "close_other_pass"] for n in names], w, color=col, label=dom)
    axs[0].set_xticks(range(4), names)
    axs[0].set_ylabel("distinct sides (10° apart), median, 25-75 %")
    axs[0].set_title("sides seen of one entity")
    axs[0].legend(fontsize=8)
    axs[1].set_xticks(range(4), names)
    axs[1].set_ylabel("share")
    axs[1].set_title("two looks within 10° (for windows: from other passes)")
    fig.suptitle("Aspect coverage of true entities (true aspect, seed 7)", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/aspect-coverage.png", dpi=110)
    plt.close(fig)

    # 7. Class mean RCS against aspect (seed 3), a few classes.
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    names = [n.decode() for n in D["class_names"]]
    x = (np.arange(C3["curve"].shape[-1]) + 0.5) * C3["step"]
    for cname, bw, col in [("car", 2, blue), ("tractor_trailer", 2, orange), ("bulk_carrier", 0, green), ("fishing_boat", 0, red), ("airliner", 1, grey)]:
        k = names.index(cname)
        ax.plot(x, C3["curve"][k, bw], color=col, label=f"{cname} ({int(C3['bws'][bw] / 1e6)} MHz)")
    ax.set_xlabel("folded aspect (deg from the nose)")
    ax.set_ylabel("mean RCS (dBsm)")
    ax.set_title("Class mean RCS against aspect, learned on seed 3")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}/class-rcs-vs-aspect.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- noise runs

NOISE_FEATS = ["rcs_dbsm", "snr_db", "extent_m", "rcs_per_m", "peak_share", "n_strong", "fill", "even"]


def noise_kinds(D):
    """Kind of each look ("real" for targets) and its fixed place, if any."""
    names = [n.decode() for n in D["note_names"]]
    kind_of = np.array([n.split(" ")[0] if n else "" for n in names], object)
    spot_of = np.array([n.split("spot:")[1] if "spot:" in n else "" for n in names], object)
    kind = np.where(D["noise"], kind_of[D["note"]], "real")
    kind = np.where(kind == "", "other", kind)
    return kind, spot_of[D["note"]]


def look_table(D):
    D["rcs_per_m"] = D["rcs_dbsm"] - 10 * np.log10(np.maximum(D["extent_m"], D["resolution_m"]))
    X = np.stack([D[k].astype(float) for k in NOISE_FEATS], 1)
    X[:, NOISE_FEATS.index("n_strong")] = np.log1p(X[:, NOISE_FEATS.index("n_strong")])
    X[:, NOISE_FEATS.index("extent_m")] = np.log1p(X[:, NOISE_FEATS.index("extent_m")])
    return np.hstack([X, np.eye(3)[D["mode"]]])


def noise_run(a, r):
    """Noise against real looks in one pair of noise recordings (seed 3 learns,
    seed 7 is measured)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    Dtr = derive(load(f"{a.data}/n{r}s3.npz", f"{a.cache}/n{r}s3-feat.npz"))
    D = derive(load(f"{a.data}/n{r}s7.npz", f"{a.cache}/n{r}s7-feat.npz"))
    D["bearing_to_radar_deg"] = np.load(f"{a.data}/n{r}s7.npz")["bearing_to_radar_deg"]
    ktr, _ = noise_kinds(Dtr)
    kind, spot = noise_kinds(D)
    Xtr, X = look_table(Dtr), look_table(D)
    real_tr = Dtr["entity"] >= 0
    keep_tr = real_tr | Dtr["noise"]
    real, nz = D["entity"] >= 0, D["noise"]
    out = {"looks": int(len(kind)), "real": int(real.sum()), "noise": int(nz.sum()),
           "ratio": round(float(nz.sum() / max(real.sum(), 1)), 2),
           "kinds": {k: int(np.sum(kind == k)) for k in np.unique(kind)},
           "noise_in_tracks": round(float((D["track"][nz] >= 0).mean()), 3) if nz.any() else None}
    # One feature at a time: the direction is taken from seed 3.
    one = {}
    for j, f in enumerate(NOISE_FEATS):
        sgn = 1 if roc_auc_score(real_tr[keep_tr], Xtr[keep_tr, j]) >= 0.5 else -1
        row = {"real": spread(D[f][real])}
        for k in sorted(set(kind[nz])):
            m = kind == k
            if m.sum() < 20:
                continue
            y = np.r_[np.ones(real.sum(), bool), np.zeros(m.sum(), bool)]
            row[k] = dict(auc=round(float(roc_auc_score(y, sgn * np.r_[X[real, j], X[m, j]])), 3), **spread(D[f][m]))
        y = np.r_[np.ones(real.sum(), bool), np.zeros(nz.sum(), bool)]
        row["all noise auc"] = round(float(roc_auc_score(y, sgn * np.r_[X[real, j], X[nz, j]])), 3)
        one[f] = row
    out["single_feature"] = one
    # All of them in a logistic regression, learned on seed 3.
    sc = StandardScaler().fit(Xtr[keep_tr])
    lr = LogisticRegression(max_iter=500, class_weight="balanced").fit(sc.transform(Xtr[keep_tr]), real_tr[keep_tr])
    p = lr.predict_proba(sc.transform(X))[:, 1]
    m = real | nz
    res = {"auc": round(float(roc_auc_score(real[m], p[m])), 4)}
    for keep in [0.99, 0.95]:
        thr = np.quantile(p[real], 1 - keep)
        res[f"noise_left_at_{int(keep * 100)}%_real_kept"] = round(float(np.mean(p[nz] >= thr)), 4)
        res[f"by_kind_left_at_{int(keep * 100)}%"] = {k: round(float(np.mean(p[kind == k] >= thr)), 3) for k in sorted(set(kind[nz]))}
    res["coef"] = dict(zip(NOISE_FEATS + ["ground", "maritime", "air"], [round(float(c), 2) for c in lr.coef_[0]]))
    out["logistic_single_look"] = res
    # Several kinds of noise lie on both sides of real looks (too even, or too
    # peaked), which a line cannot follow: boosted trees on the same features.
    from sklearn.ensemble import HistGradientBoostingClassifier
    w = np.where(real_tr[keep_tr], 0.5 / real_tr[keep_tr].mean(), 0.5 / (~real_tr[keep_tr]).mean())
    hb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0).fit(Xtr[keep_tr], real_tr[keep_tr], sample_weight=w)
    p = hb.predict_proba(X)[:, 1]
    res = {"auc": round(float(roc_auc_score(real[m], p[m])), 4)}
    for keep in [0.99, 0.95]:
        thr = np.quantile(p[real], 1 - keep)
        res[f"noise_left_at_{int(keep * 100)}%_real_kept"] = round(float(np.mean(p[nz] >= thr)), 4)
        res[f"by_kind_left_at_{int(keep * 100)}%"] = {k: round(float(np.mean(p[kind == k] >= thr)), 3) for k in sorted(set(kind[nz]))}
    out["boosted_single_look"] = res
    kept = p >= np.quantile(p[real], 0.05)  # what the trees keep with 95 % of real looks
    alike = Alike(D)
    out["repeats"] = repeats(D, kind, spot, real, kept, alike)
    # Shape of noise against real looks at the same bandwidth and grazing within 5.
    key = np.searchsorted([1.5e8, 3e8, 6e8], D["bandwidth_hz"]).astype(np.int64)
    pool = np.r_[RNG.choice(np.flatnonzero(nz), min(nz.sum(), 20000), replace=False),
                 RNG.choice(np.flatnonzero(real), min(real.sum(), 20000), replace=False)]
    A, B = [], []
    for k in np.unique(key[pool]):
        h = pool[key[pool] == k]
        h = h[np.argsort(D["grazing_deg"][h])]
        i, j = window_pairs(D["grazing_deg"][h], 5.0)
        if len(i) > 600000:
            s = RNG.choice(len(i), 600000, replace=False)
            i, j = i[s], j[s]
        A.append(h[i])
        B.append(h[j])
    A, B = np.concatenate(A), np.concatenate(B)
    # noise first
    sw = ~nz[A] & nz[B]
    A[sw], B[sw] = B[sw], A[sw]
    sh = {}
    other = real[A] & real[B] & (D["entity"][A] != D["entity"][B])
    refs = {"real, other entity": other, "real, other entity of the class": other & (D["true_class"][A] == D["true_class"][B])}
    for k in sorted(set(kind[nz])) + list(refs):
        m = refs[k] if k in refs else (kind[A] == k) & real[B]
        idx = np.flatnonzero(m)
        if len(idx) < 20:
            continue
        idx = RNG.choice(idx, min(len(idx), 4000), replace=False)
        sh[k] = dict(alike=spread(alike(A[idx], B[idx])), drcs=spread(np.abs(D["rcs_dbsm"][A[idx]] - D["rcs_dbsm"][B[idx]])))
    out["against_real_same_bw_grazing5"] = sh
    return out, D, kind


def repeats(D, kind, spot, real, kept, alike):
    """Fixed places seen again, against real entities seen again: pairs of looks
    of one place (or one entity) in other passes, the same bandwidth and grazing
    within 5 degrees, by how far the view turned between them. A place keeps its
    shape whatever the view; a target's profile changes with its aspect."""
    rep = {}
    has = np.flatnonzero(spot != "")
    if len(has) == 0:
        return rep
    names, inv = np.unique(spot[has], return_inverse=True)
    passes = np.array([len(np.unique(D["pass"][has[inv == k]])) for k in range(len(names))])
    rep["places"], rep["looks_at_places"] = int(len(names)), int(len(has))
    rep["looks_per_place"] = spread(np.bincount(inv))
    rep["places_in_2_or_more_passes"] = round(float(np.mean(passes >= 2)), 3)
    rep["looks_at_places_by_kind"] = {k: int(np.sum(kind[has] == k)) for k in sorted(set(kind[has]))}
    rep["looks_at_places_kept_by_trees"] = round(float(kept[has].mean()), 3)

    def pairs_of(groups, cap):
        order = groups[0]
        cuts = np.flatnonzero(groups[1][order][1:] != groups[1][order][:-1]) + 1
        A, B = [], []
        for g in np.split(order, cuts):
            if len(g) > cap:
                g = RNG.choice(g, cap, replace=False)
            i, j = np.triu_indices(len(g), 1)
            A.append(g[i])
            B.append(g[j])
        return np.concatenate(A), np.concatenate(B)

    order = has[np.argsort(spot[has], kind="stable")]
    sa, sb = pairs_of((order, spot), 30)
    ra_ = np.flatnonzero(real & np.isfinite(D["fa_true"]))
    ra_ = ra_[np.argsort(D["entity"][ra_], kind="stable")]
    ea, eb = pairs_of((ra_, D["entity"]), 40)
    ds = diffs(D, sa, sb, ["drcs", "dg", "sbw", "spass", "dext"])
    de = diffs(D, ea, eb, ["drcs", "dg", "sbw", "spass", "dext", "side"])
    ms = ds["sbw"] & (ds["dg"] <= 5) & ~ds["spass"]
    me = de["sbw"] & (de["dg"] <= 5) & ~de["spass"]
    view_s = turn(D["bearing_to_radar_deg"][sa], D["bearing_to_radar_deg"][sb])
    view_e = de["side"]  # the change of true aspect
    edges = [0, 10, 30, 90, 181]
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        row = {"lo": lo, "hi": hi}
        for name, m, a_, b_, d_, v in [("place", ms, sa, sb, ds, view_s), ("entity", me, ea, eb, de, view_e)]:
            idx = np.flatnonzero(m & (v >= lo) & (v < hi))
            sub = RNG.choice(idx, min(len(idx), 4000), replace=False) if len(idx) else idx
            al = alike(a_[sub], b_[sub]) if len(sub) else np.array([])
            row[name] = dict(n=int(len(idx)), alike=spread(al), drcs=spread(d_["drcs"][idx]), dext=spread(d_["dext"][idx]))
            row[name + "_scores"] = (al, d_["drcs"][sub], d_["dext"][sub], kept[a_[sub]] & kept[b_[sub]], D["entity"][a_[sub]] if name == "entity" else None)
        # How well each score tells a pair of one place from a pair of one entity.
        ps, pe = row.pop("place_scores"), row.pop("entity_scores")
        if len(ps[0]) >= 20 and len(pe[0]) >= 20:
            y = np.r_[np.ones(len(ps[0]), bool), np.zeros(len(pe[0]), bool)]
            row["auc_place_vs_entity"] = {
                "alike": round(float(roc_auc_score(y, np.r_[ps[0], pe[0]])), 3),
                "-drcs": round(float(roc_auc_score(y, -np.r_[ps[1], pe[1]])), 3),
                "-dext": round(float(roc_auc_score(y, -np.r_[ps[2], pe[2]])), 3)}
            kp, ke = ps[3], pe[3]
            if kp.sum() >= 20 and ke.sum() >= 20:
                y = np.r_[np.ones(kp.sum(), bool), np.zeros(ke.sum(), bool)]
                row["auc_place_vs_entity_both_kept_by_trees"] = dict(
                    pairs_place=int(kp.sum()), pairs_entity=int(ke.sum()),
                    alike=round(float(roc_auc_score(y, np.r_[ps[0][kp], pe[0][ke]])), 3),
                    **{"-drcs": round(float(roc_auc_score(y, -np.r_[ps[1][kp], pe[1][ke]])), 3)})
        rows.append(row)
    rep["by_change_of_view"] = rows
    rep["place_pairs_by_kind"] = {k: int(np.sum(ms & (kind[sa] == k))) for k in sorted(set(kind[has]))}
    return rep


def noise_plot(D, kind, r, out):
    kinds = [k for k in ["real", "false_alarm", "sea_spike", "coast_clutter", "land_clutter", "rain_clutter", "wind_turbine", "clutter_discrete"] if np.sum(kind == k) >= 20]
    fig, axs = plt.subplots(1, 4, figsize=(13, 4.2))
    for ax, f, lab in [(axs[0], "rcs_dbsm", "RCS (dBsm)"), (axs[1], "extent_m", "extent (m)"), (axs[2], "fill", "share of chip above noise"), (axs[3], "even", "power std / mean over extent")]:
        data = [D[f][kind == k] for k in kinds]
        ax.boxplot(data, showfliers=False, orientation="horizontal")
        ax.set_yticks(range(1, len(kinds) + 1), kinds if ax is axs[0] else [""] * len(kinds), fontsize=8)
        ax.set_xlabel(lab)
        if f == "extent_m":
            ax.set_xscale("symlog", linthresh=1)
            ax.set_xlim(left=0)
    fig.suptitle(f"Noise kinds against real looks, noise ratio {r}, seed 7 (boxes 25-75 %, whiskers 1.5 IQR)", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/noise-kinds-ratio{r}.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-data", default="/home/user/work")
    ap.add_argument("-out", default="docs/fusion")
    ap.add_argument("-cache", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("-train", default="dev3")
    ap.add_argument("-test", default="dev7")
    ap.add_argument("-noise", default="", help="noise ratios to study instead, as 0.1,1,10: needs n<r>s3.npz and n<r>s7.npz")
    a = ap.parse_args()
    if a.noise:
        plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
        R = {}
        os.makedirs(f"{a.out}/plots/multilook", exist_ok=True)
        for r in a.noise.split(","):
            if not (os.path.exists(f"{a.data}/n{r}s3.npz") and os.path.exists(f"{a.data}/n{r}s7.npz")):
                log("no looks for ratio", r)
                continue
            R[r], D, kind = noise_run(a, r)
            noise_plot(D, kind, r, f"{a.out}/plots/multilook")
            log("ratio", r, R[r]["logistic_single_look"]["auc"])
        os.makedirs(f"{a.out}/results", exist_ok=True)
        with open(f"{a.out}/results/multilook-rcs-noise.json", "w") as f:
            json.dump(R, f, indent=1, default=float)
        return
    D3 = derive(load(f"{a.data}/{a.train}.npz", f"{a.cache}/{a.train}-feat.npz"))
    C3 = class_curves(D3)
    D = derive(load(f"{a.data}/{a.test}.npz", f"{a.cache}/{a.test}-feat.npz"))
    D["resid"] = normalise(D, C3, "fa_est")
    D["resid_t"] = normalise(D, C3, "fa_true")
    G = dict(np.load(f"{a.data}/{a.test}-groups.npz").items())
    global ECLASS, DOMAIN_OF_CLASS
    ECLASS, DOMAIN_OF_CLASS = D["entity_class"].astype(int), D["class_domain"].astype(int)
    R = {"data": {"train": a.train, "test": a.test}}
    alike = Alike(D)
    P = q1(D, R)
    length_accuracy(D, R, length_scale(D3))
    individuality(D, R)
    log("individuality", R["individuality"])
    shape_vs_aspect(D, P, R, alike)
    q2q3(D, P, R, alike)
    groups(D, G, R, alike)
    R["_nz"], R["_real"] = noise_study(D, R, alike)
    coverage(D, G, R)
    plots(D, P, R, C3, f"{a.out}/plots/multilook")
    del R["_nz"], R["_real"]
    os.makedirs(f"{a.out}/results", exist_ok=True)
    with open(f"{a.out}/results/multilook-rcs.json", "w") as f:
        json.dump(R, f, indent=1, default=float)
    log("done")


if __name__ == "__main__":
    sys.exit(main())
