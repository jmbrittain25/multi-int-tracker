"""Score extractors of many radar looks on the same groups and pairs.

  python3 scripts/multilook/score.py LOOKS GROUPS OUTDIR NAME=PRED.npz [NAME=PRED.npz ...]

LOOKS is a file of `fusion looks`, GROUPS one of groups.py, and each PRED what
`fusion multilook` writes. A Python extractor writes the same keys (np.savez):

  g_n            int[G]      looks used in group g (optional: else the size of the group)
  g_span         float[G]    degrees of folded aspect covered (optional: else from est_aspect_deg)
  g_length       float[G]    metres, NaN if none; g_length_sigma one sigma
  g_width        float[G]    metres, NaN if none; g_width_sigma one sigma
  g_class_post   float[G,C]  posterior over class_names of LOOKS, NaN rows if none
  row_noise_0    float[R]    chance that row r is a false alarm, judged in its group of
  row_noise_1                kind 0 (truth), 1 (pass) or 2 (window); NaN if in none.
  row_noise_2                Rows that are in no group but were added to one (fusion
                             multilook -inject) have a value too and count.
  pair_same      float[P]    score that pair p of GROUPS is one entity: higher is more alike

Writes OUTDIR/score.json and PNGs. score.json:

  {NAME: {KIND: M, ..., "pairs": P}}   KIND is truth, pass or window
  M = {"groups": n with a true entity,
       "class_top1": share right, "class_coverage": share with a posterior,
       "class_top1_by_domain": {"ground": .., "maritime": .., "air": ..},
       "length_rel_err_median": median |L - true| / true, "length_coverage": share with L,
       "width_rel_err_median", "width_coverage": the same for width,
       "noise_auc": ROC AUC of row_noise over looks in groups (NaN without both labels),
       "noise_looks": n, "noise_positives": n,
       "by_n": {BIN: M without the by_ keys}, "by_span": {BIN: ...}}
  P = {"n", "same", "auc", "tpr_at_1pct_fpr",
       "same_class_negatives": negatives whose two entities are of one class,
       "auc_in_class", "tpr_at_1pct_fpr_in_class": against those only, weighted to the
           class mix of the positives, so that telling classes apart does not count,
       "by_n": {BIN: {n, same, auc, tpr_at_1pct_fpr, auc_in_class}}, "by_span": {...}}
       pairs are binned by the smaller N and span of their two groups

  N bins: 1, 2, 3-4, 5-8, 9-16, 17+     span bins (degrees): 0-10, 10-30, 30-60, 60-90, 90+
"""
import json
import os
import sys

import numpy as np

KINDS = ["truth", "pass", "window"]
DOMAINS = ["ground", "maritime", "air"]
N_BINS = [("1", 1, 1), ("2", 2, 2), ("3-4", 3, 4), ("5-8", 5, 8), ("9-16", 9, 16), ("17+", 17, 10**9)]
SPAN_BINS = [("0-10", 0, 10), ("10-30", 10, 30), ("30-60", 30, 60), ("60-90", 60, 90), ("90+", 90, 1e9)]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def auc(score, label):
    """ROC AUC with ties shared; NaN without both labels."""
    s, y = np.asarray(score, float), np.asarray(label, bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    p, n = y.sum(), (~y).sum()
    if p == 0 or n == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - p * (p + 1) / 2) / (p * n))


def wauc(score, label, weight):
    """ROC AUC with a weight on every negative (positives weigh one), ties half."""
    s, y, w = np.asarray(score, float), np.asarray(label, bool), np.asarray(weight, float)
    ok = np.isfinite(s) & (y | (w > 0))
    s, y, w = s[ok], y[ok], w[ok]
    if y.sum() == 0 or w[~y].sum() == 0:
        return float("nan")
    ns, nw = s[~y], w[~y]
    o = np.argsort(ns)
    ns, cw = ns[o], np.concatenate([[0], np.cumsum(nw[o])])
    lo = np.searchsorted(ns, s[y], "left")
    hi = np.searchsorted(ns, s[y], "right")
    return float(np.sum(cw[lo] + 0.5 * (cw[hi] - cw[lo])) / (y.sum() * cw[-1]))


def wtpr_at(score, label, weight, fpr=0.01):
    s, y, w = np.asarray(score, float), np.asarray(label, bool), np.asarray(weight, float)
    ok = np.isfinite(s)
    s, y, w = s[ok], y[ok], w[ok]
    neg = ~y & (w > 0)
    if y.sum() == 0 or not neg.any():
        return float("nan")
    o = np.argsort(-s[neg])
    cw = np.cumsum(w[neg][o]) / w[neg].sum()
    k = np.searchsorted(cw, fpr, "right")
    thr = s[neg][o][min(k, len(o) - 1)]
    return float(np.mean(s[y] > thr))


def class_weights(y, ca, cb):
    """Weights that keep only negatives of one class and give them the class mix
    of the positives: identity within a class, not the class told apart."""
    w = np.zeros(len(y))
    neg = ~y & (ca == cb) & (ca >= 0)
    for c in np.unique(ca[y]):
        npos, nneg = np.sum(y & (ca == c)), np.sum(neg & (ca == c))
        if nneg:
            w[neg & (ca == c)] = npos / nneg
    return w


def tpr_at(score, label, fpr=0.01):
    s, y = np.asarray(score, float), np.asarray(label, bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    thr = np.quantile(s[~y], 1 - fpr)
    return float(np.mean(s[y] > thr))


def folded(a):
    a = np.mod(a, 360.0)
    return np.where(a > 180, 360 - a, a)


def group_metrics(sel, truth, pred, noise_rows):
    """Metrics over groups sel (indices) of one kind."""
    t_cls, t_len, t_wid, dom = truth
    m = {"groups": int(len(sel))}
    if len(sel):
        post = pred["g_class_post"][sel]
        has = np.all(np.isfinite(post), axis=1) & (t_cls[sel] >= 0)
        top = np.argmax(np.nan_to_num(post, nan=-1), axis=1)
        right = has & (top == t_cls[sel])
        m["class_coverage"] = float(has.mean())
        m["class_top1"] = float(right[has].mean()) if has.any() else float("nan")
        m["class_top1_by_domain"] = {d: (float(right[has & (dom[sel] == k)].mean()) if (has & (dom[sel] == k)).any() else float("nan"))
                                     for k, d in enumerate(DOMAINS)}
        for key, tv in (("length", t_len), ("width", t_wid)):
            v = pred["g_" + key][sel]
            ok = np.isfinite(v) & (tv[sel] > 0)
            m[key + "_coverage"] = float(ok.mean())
            m[key + "_rel_err_median"] = float(np.median(np.abs(v[ok] - tv[sel][ok]) / tv[sel][ok])) if ok.any() else float("nan")
    if noise_rows is not None:
        s, y = noise_rows
        m["noise_looks"] = int(np.isfinite(s).sum())
        m["noise_positives"] = int((y & np.isfinite(s)).sum())
        m["noise_auc"] = auc(s, y)
    return m


def score(looks, groups, preds):
    z, g = looks, groups
    G = len(g["g_kind"])
    start, rows = g["g_start"], g["g_rows"]
    sizes = np.diff(start)
    ent = g["g_entity"]
    ok = ent >= 0
    t_cls = np.where(ok, z["entity_class"][np.maximum(ent, 0)], -1)
    t_len = np.where(ok, z["entity_length_m"][np.maximum(ent, 0)], np.nan)
    t_wid = np.where(ok, z["entity_width_m"][np.maximum(ent, 0)], np.nan)
    dom = g["g_domain"]
    fa = folded(z["est_aspect_deg"].astype(float))
    span_all = np.array([np.ptp(fa[rows[start[i]:start[i + 1]]]) if sizes[i] else np.nan for i in range(G)])
    # The group of each kind that holds each row, to bin noise by N and span.
    row_group = np.full((3, len(z["t"])), -1, np.int64)
    for i in range(G):
        row_group[g["g_kind"][i], rows[start[i]:start[i + 1]]] = i
    noise = z["noise"].astype(bool)
    out = {}
    for name, p in preds.items():
        n = p["g_n"] if "g_n" in p else sizes
        span = p["g_span"] if "g_span" in p else span_all
        span = np.where(np.isfinite(span), span, span_all)
        res = {}
        for k, kname in enumerate(KINDS):
            sel = np.flatnonzero((g["g_kind"] == k) & ok)
            s = p.get(f"row_noise_{k}")
            rn = None
            if s is not None:
                s = np.asarray(s, float)
                rn = (s, noise)
            m = group_metrics(sel, (t_cls, t_len, t_wid, dom), p, rn)
            for bname, bins, val in (("by_n", N_BINS, n), ("by_span", SPAN_BINS, span)):
                m[bname] = {}
                for label, lo, hi in bins:
                    inb = (val >= lo) & (val <= hi) if bname == "by_n" else (val >= lo) & (val < hi)
                    sub = sel[inb[sel]]
                    nr = None
                    if s is not None:
                        rg = row_group[k]
                        # Rows in groups of this bin; rows added to groups keep NaN here.
                        member = (rg >= 0) & inb[np.maximum(rg, 0)]
                        nr = (np.where(member, s, np.nan), noise)
                    m[bname][label] = group_metrics(sub, (t_cls, t_len, t_wid, dom), p, nr)
            res[kname] = m
        if "pair_same" in p:
            a, b, y = g["p_a"], g["p_b"], g["p_same"].astype(bool)
            sc = np.asarray(p["pair_same"], float)
            cw = class_weights(y, t_cls[a], t_cls[b])
            pr = {"n": int(len(y)), "same": int(y.sum()), "auc": auc(sc, y), "tpr_at_1pct_fpr": tpr_at(sc, y),
                  "same_class_negatives": int((cw > 0).sum()), "auc_in_class": wauc(sc, y, cw),
                  "tpr_at_1pct_fpr_in_class": wtpr_at(sc, y, cw)}
            pn, ps = np.minimum(n[a], n[b]), np.minimum(span[a], span[b])
            for bname, bins, val in (("by_n", N_BINS, pn), ("by_span", SPAN_BINS, ps)):
                pr[bname] = {}
                for label, lo, hi in bins:
                    inb = (val >= lo) & (val <= hi) if bname == "by_n" else (val >= lo) & (val < hi)
                    pr[bname][label] = {"n": int(inb.sum()), "same": int(y[inb].sum()), "auc": auc(sc[inb], y[inb]),
                                        "tpr_at_1pct_fpr": tpr_at(sc[inb], y[inb]),
                                        "auc_in_class": wauc(sc[inb], y[inb], cw[inb])}
            res["pairs"] = pr
        out[name] = res
    return out


def plots(result, outdir, preds, groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(result)
    metrics = [("class_top1", "class right (top 1)"), ("length_rel_err_median", "median length error (share)"),
               ("width_rel_err_median", "median width error (share)"), ("noise_auc", "noise ROC AUC")]
    for bname, bins, xl in (("by_n", N_BINS, "looks in the group"), ("by_span", SPAN_BINS, "folded aspect span (degrees)")):
        for kname in KINDS:
            fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), dpi=110)
            for ax, (key, title) in zip(axes, metrics):
                for i, nm in enumerate(names):
                    r = result[nm].get(kname, {}).get(bname, {})
                    y = [r.get(lb, {}).get(key, np.nan) for lb, _, _ in bins]
                    ax.plot(range(len(bins)), y, marker="o", ms=6, lw=2, color=COLORS[i % len(COLORS)], label=nm)
                ax.set_xticks(range(len(bins)), [lb for lb, _, _ in bins])
                ax.set_title(title, fontsize=10)
                ax.set_xlabel(xl, fontsize=9)
                ax.grid(alpha=0.25)
            axes[0].legend(fontsize=9, frameon=False)
            fig.suptitle(f"{kname} groups: what more looks bring, {bname.replace('_', ' ')}", fontsize=11)
            fig.tight_layout()
            fig.savefig(os.path.join(outdir, f"{kname}_{bname}.png"))
            plt.close(fig)
    # Identity: ROC of the pairs and AUC by N.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=110)
    y = groups["p_same"].astype(bool)
    for i, nm in enumerate(names):
        p = preds[nm]
        if "pair_same" not in p:
            continue
        s = np.asarray(p["pair_same"], float)
        ok = np.isfinite(s)
        order = np.argsort(-s[ok])
        yy = y[ok][order]
        tp, fp = np.cumsum(yy) / max(yy.sum(), 1), np.cumsum(~yy) / max((~yy).sum(), 1)
        c = COLORS[i % len(COLORS)]
        axes[0].plot(fp, tp, lw=2, color=c, label=f"{nm} (AUC {result[nm]['pairs']['auc']:.3f})")
        for ax, bname, bins in ((axes[1], "by_n", N_BINS), (axes[2], "by_span", SPAN_BINS)):
            r = result[nm]["pairs"][bname]
            ax.plot(range(len(bins)), [r[lb]["auc"] for lb, _, _ in bins], marker="o", ms=6, lw=2, color=c, label=f"{nm}, all")
            ax.plot(range(len(bins)), [r[lb]["auc_in_class"] for lb, _, _ in bins], marker="s", ms=6, lw=2, ls="--", color=c,
                    label=f"{nm}, within class")
            ax.set_xticks(range(len(bins)), [lb for lb, _, _ in bins])
    axes[0].set_xscale("log")
    axes[0].set_xlim(1e-3, 1)
    axes[0].set_xlabel("false joins (share of other pairs)")
    axes[0].set_ylabel("true joins (share)")
    axes[0].legend(fontsize=9, frameon=False)
    axes[0].set_title("joining window groups: ROC", fontsize=10)
    axes[1].set_title("ROC AUC by the fewer looks of the two", fontsize=10)
    axes[1].legend(fontsize=8, frameon=False)
    axes[1].set_xlabel("looks")
    axes[2].set_title("ROC AUC by the smaller span of the two", fontsize=10)
    axes[2].set_xlabel("folded aspect span (degrees)")
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.suptitle("Is a later track the same entity? (pairs of window groups)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "pairs.png"))
    plt.close(fig)


def table(result):
    lines = []
    for nm, r in result.items():
        for kname in KINDS:
            m = r.get(kname)
            if not m:
                continue
            lines.append(f"{nm:10s} {kname:7s} groups {m['groups']:6d}  class {m.get('class_top1', np.nan):.3f}  "
                         f"length {m.get('length_rel_err_median', np.nan):.3f}  width {m.get('width_rel_err_median', np.nan):.3f}  "
                         f"noise AUC {m.get('noise_auc', np.nan):.3f} ({m.get('noise_positives', 0)} of {m.get('noise_looks', 0)})")
        if "pairs" in r:
            p = r["pairs"]
            lines.append(f"{nm:10s} pairs   {p['n']:6d} ({p['same']} same)  AUC {p['auc']:.3f}  TPR at 1% FPR {p['tpr_at_1pct_fpr']:.3f}  "
                         f"within class: AUC {p['auc_in_class']:.3f}  TPR at 1% FPR {p['tpr_at_1pct_fpr_in_class']:.3f}")
    return "\n".join(lines)


def main(argv):
    if len(argv) < 4:
        print(__doc__)
        sys.exit(2)
    looks = np.load(argv[0], allow_pickle=False)
    groups = np.load(argv[1], allow_pickle=False)
    outdir = argv[2]
    os.makedirs(outdir, exist_ok=True)
    z = {k: looks[k] for k in ["t", "est_aspect_deg", "noise", "entity_class", "entity_length_m", "entity_width_m"]}
    g = {k: groups[k] for k in groups.files}
    preds = {}
    for a in argv[3:]:
        name, path = a.split("=", 1) if "=" in a else (os.path.splitext(os.path.basename(a))[0], a)
        f = np.load(path, allow_pickle=False)
        preds[name] = {k: f[k] for k in f.files}
    result = score(z, g, preds)
    with open(os.path.join(outdir, "score.json"), "w") as f:
        json.dump(result, f, indent=1, allow_nan=True)
    plots(result, outdir, preds, g)
    print(table(result))


if __name__ == "__main__":
    main(sys.argv[1:])
