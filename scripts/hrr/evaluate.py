#!/usr/bin/env python3
"""Judges the CNN and the classical baselines on a test dump.

    nice -n 10 python3 scripts/hrr/evaluate.py -train /home/user/data/hrr/s3 -test /home/user/data/hrr/s7 \\
        -models cnn=/home/user/data/results/learn/models/base,cnn-aspect=/home/user/data/results/learn/models/aspect \\
        -baselines /home/user/data/results/learn/baselines/base -bench bench.txt -o /home/user/data/results/learn/learn.json

The train dump gives thresholds (from its last 25 %, as a tracker would set
them before it sees the test) and the baselines if they are not fitted yet. The
test dump is read only here. docs/hotpath/learn_plots.py draws the JSON.
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baselines  # noqa: E402
import data  # noqa: E402
from export import load as load_net  # noqa: E402

DROPS = [0.9, 0.99, 0.999]
ASPECT_BINS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90.001]
DASPECT_BINS = [0, 10, 20, 45, 90, 180.001]
# Coarse groups of the classes in internal/class, by kind and size, for an
# accuracy that forgives mixing up like things.
COARSE = {
    "car": "small vehicle", "pickup": "small vehicle",
    "box_truck": "truck or bus", "tractor_trailer": "truck or bus", "bus": "truck or bus", "radar_vehicle": "truck or bus",
    "tracked_vehicle": "tracked or amphibious", "amphibious_vehicle": "tracked or amphibious",
    "container_ship": "large ship", "bulk_carrier": "large ship", "tanker": "large ship", "ferry": "large ship", "frigate": "large ship",
    "fishing_boat": "boat", "patrol_boat": "boat", "fast_boat": "boat",
    "airliner": "large aircraft", "widebody": "large aircraft", "transport": "large aircraft", "turboprop": "large aircraft",
    "business_jet": "small aircraft", "light_aircraft": "small aircraft", "helicopter": "small aircraft", "fighter": "small aircraft",
    "drone": "small aircraft", "seaplane": "small aircraft",
}


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("-train", required=True)
    p.add_argument("-test", required=True)
    p.add_argument("-models", required=True, help="name=folder,...")
    p.add_argument("-baselines", required=True, help="folder; fitted on -train if missing")
    p.add_argument("-bench", default="", help="output of go test -bench in internal/hrr/nn")
    p.add_argument("-o", required=True)
    p.add_argument("-seed", type=int, default=5)
    p.add_argument("-threads", type=int, default=2)
    p.add_argument("-skip-noise", default="", help="models whose noise output is not judged, name,...")
    return p.parse_args()


def r(x, n=4):
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), n)
    return x


def curve_roc(score, y):
    """ROC with noise as positive: noise dropped against true detections lost, on
    a log grid of the latter."""
    fpr, tpr, _ = roc_curve(y, score)
    grid = np.concatenate([[0], np.logspace(-5, 0, 81)])
    return dict(lost=[r(g, 6) for g in grid], dropped=[r(float(np.interp(g, fpr, tpr)), 5) for g in grid])


def curve_pr(score, y):
    p, rc, _ = precision_recall_curve(y, score)
    grid = np.linspace(0, 1, 101)
    # Precision at a recall: the best at that recall or more.
    order = np.argsort(rc)
    rc, p = rc[order], p[order]
    best = np.maximum.accumulate(p[::-1])[::-1]
    return dict(recall=[r(g) for g in grid], precision=[r(float(best[min(np.searchsorted(rc, g), len(best) - 1)])) for g in grid])


def operating(score, y):
    """Share of true detections lost when the threshold drops 90, 99 and 99.9 %
    of the noise."""
    nz, tr = score[y], score[~y]
    out = []
    for q in DROPS:
        if len(nz) == 0:
            out.append(None)
            continue
        thr = np.quantile(nz, 1 - q, method="lower")
        out.append(dict(drop=q, threshold=r(float(thr), 6), lost=r(float((tr >= thr).mean()), 6), reliable=bool(len(nz) * (1 - q) >= 5)))
    return out


def noise_block(score, y, curves=True):
    if y.sum() == 0 or (~y).sum() == 0:
        return None
    o = dict(n_noise=int(y.sum()), n_true=int((~y).sum()), auc=r(roc_auc_score(y, score), 6), ap=r(average_precision_score(y, score), 6),
             ops=operating(score, y))
    if curves:
        o["roc"], o["pr"] = curve_roc(score, y), curve_pr(score, y)
    return o


def reliability(logit, y, shift):
    """Reliability of the noise probability after shifting the logit by the log of
    the test's noise odds: predicted against seen, in ten bins."""
    p = 1 / (1 + np.exp(-(logit + shift)))
    bins = np.linspace(0, 1, 11)
    rows = []
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.sum():
            rows.append(dict(lo=r(lo), hi=r(hi), n=int(m.sum()), predicted=r(float(p[m].mean())), seen=r(float(y[m].mean()))))
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return dict(shift=r(shift), ece=r(float(ece), 5), bins=rows, logloss=r(float(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))), 5))


def class_block(prob, lab, names, modes):
    m = lab >= 0
    if m.sum() == 0:
        return None
    p, y = prob[m], lab[m]
    top = np.argsort(-p, 1)
    o = dict(n=int(m.sum()), top1=r(float((top[:, 0] == y).mean())), top3=r(float((top[:, :3] == y[:, None]).any(1).mean())),
             logloss=r(float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-9)))))
    coarse = sorted(set(COARSE.get(n, "other") for n in names))
    ci = {c: i for i, c in enumerate(coarse)}
    cmap = np.array([ci[COARSE.get(n, "other")] for n in names])
    pc = np.zeros((len(p), len(coarse)))
    for j in range(len(names)):
        pc[:, cmap[j]] += p[:, j]
    o["coarse"] = r(float((pc.argmax(1) == cmap[y]).mean()))
    o["by_mode"] = {}
    mm = modes[m]
    for md in sorted(set(mm)):
        k = mm == md
        o["by_mode"][md] = dict(n=int(k.sum()), top1=r(float((top[k, 0] == y[k]).mean())), coarse=r(float((pc[k].argmax(1) == cmap[y[k]]).mean())))
    conf = np.zeros((len(names), len(names)))
    np.add.at(conf, (y, top[:, 0]), 1)
    o["confusion"] = (conf / np.maximum(conf.sum(1, keepdims=True), 1)).round(3).tolist()
    o["support"] = conf.sum(1).astype(int).tolist()
    o["coarse_names"] = coarse
    cc = np.zeros((len(coarse), len(coarse)))
    np.add.at(cc, (cmap[y], pc.argmax(1)), 1)
    o["coarse_confusion"] = (cc / np.maximum(cc.sum(1, keepdims=True), 1)).round(3).tolist()
    return o


def length_block(mu, var, truth, aspect, modes):
    """Error of the log length and coverage of its sigma, by true aspect folded to
    0..90 (0 end on), and by mode."""
    ok = np.isfinite(truth) & np.isfinite(mu) & np.isfinite(var) & (var > 0)
    err = mu - np.log(np.where(ok, truth, 1))
    sd = np.sqrt(np.where(ok, var, 1))

    def stats(k):
        k = k & ok
        if k.sum() == 0:
            return None
        e, s = err[k], sd[k]
        return dict(n=int(k.sum()), median_abs=r(float(np.median(np.abs(e)))), rms=r(float(np.sqrt(np.mean(e * e)))),
                    bias=r(float(np.mean(e))), sigma=r(float(np.median(s))), cover1=r(float((np.abs(e) <= s).mean())),
                    cover2=r(float((np.abs(e) <= 2 * s).mean())), nll=r(float(np.mean(0.5 * np.log(2 * np.pi * s * s) + 0.5 * (e / s) ** 2))))

    fa = data.fold_aspect(aspect)
    o = dict(overall=stats(np.ones(len(mu), bool)), by_aspect=[], by_mode={})
    for lo, hi in zip(ASPECT_BINS[:-1], ASPECT_BINS[1:]):
        s = stats((fa >= lo) & (fa < hi))
        if s:
            s.update(lo=lo, hi=round(hi))
            o["by_aspect"].append(s)
    s = stats(~np.isfinite(fa))
    if s:
        o["still"] = s
    for md in sorted(set(modes)):
        o["by_mode"][md] = stats(modes == md)
        o["by_mode"][md]["by_aspect"] = []
        for lo, hi in zip(ASPECT_BINS[:-1], ASPECT_BINS[1:]):
            s = stats((fa >= lo) & (fa < hi) & (modes == md))
            if s:
                s.update(lo=lo, hi=round(hi))
                o["by_mode"][md]["by_aspect"].append(s)
    return o


def pairs(meta, lab, rng, per_class=6000):
    """Pairs of looks of one class: of the same entity and of two entities, not of
    the same dwell."""
    ent = meta["entity"].to_numpy()
    dwell = meta["dwell"].astype(str).to_numpy()
    ok = (lab >= 0) & (ent != "") & (meta["entities"].to_numpy() == 1) if "entities" in meta else (lab >= 0) & (ent != "")
    same, diff = [], []
    for c in np.unique(lab[ok]):
        idx = np.where(ok & (lab == c))[0]
        if len(idx) < 4:
            continue
        by = {}
        for i in idx:
            by.setdefault(ent[i], []).append(i)
        multi = [np.array(v) for v in by.values() if len(v) >= 2]
        if multi:
            sizes = np.array([len(v) for v in multi], float)
            pick = rng.choice(len(multi), size=per_class * 2, p=sizes / sizes.sum())
            for j in pick:
                a, b = rng.choice(multi[j], 2, replace=False)
                if dwell[a] != dwell[b]:
                    same.append((a, b))
        if len(by) >= 2:
            for _ in range(per_class):
                a, b = rng.choice(idx, 2, replace=False)
                if ent[a] != ent[b]:
                    diff.append((a, b))
    same = np.array(same).reshape(-1, 2)
    diff = np.array(diff).reshape(-1, 2)
    return same, diff


def pair_block(dist_same, dist_diff, same, diff, meta):
    """Distances of same-entity pairs against different-entity pairs, by the
    difference of true aspect and whether the satellites differ."""
    asp = meta["aspect_true"].to_numpy(float)
    sen = meta["sensor"].to_numpy()

    def keys(p):
        da = np.abs(asp[p[:, 0]] - asp[p[:, 1]])
        other = sen[p[:, 0]] != sen[p[:, 1]]
        return da, other

    das, os_ = keys(same)
    dad, od = keys(diff)
    out = dict(overall=dict(n_same=int(len(same)), n_diff=int(len(diff)), median_same=r(float(np.median(dist_same))), median_diff=r(float(np.median(dist_diff))),
                            auc=r(float(roc_auc_score(np.r_[np.ones(len(dist_same)), np.zeros(len(dist_diff))], -np.r_[dist_same, dist_diff])))), bins=[])
    for sat in (False, True):
        for lo, hi in zip(DASPECT_BINS[:-1], DASPECT_BINS[1:]):
            ks = (das >= lo) & (das < hi) & (os_ == sat)
            # Different entities: any aspect difference of the same satellite split,
            # so that the comparison is against what a wrong track would give.
            kd = (dad >= lo) & (dad < hi) & (od == sat)
            if ks.sum() < 20 or kd.sum() < 20:
                continue
            y = np.r_[np.ones(ks.sum()), np.zeros(kd.sum())]
            s = -np.r_[dist_same[ks], dist_diff[kd]]
            out["bins"].append(dict(other_satellite=sat, lo=lo, hi=round(hi), n_same=int(ks.sum()), n_diff=int(kd.sum()),
                                    median_same=r(float(np.median(dist_same[ks]))), q25_same=r(float(np.quantile(dist_same[ks], 0.25))),
                                    q75_same=r(float(np.quantile(dist_same[ks], 0.75))), median_diff=r(float(np.median(dist_diff[kd]))),
                                    auc=r(float(roc_auc_score(y, s)))))
    return out


@torch.no_grad()
def run_net(net, chips, side, bs=8192):
    out = {}
    for i in range(0, len(chips), bs):
        o = net.infer(torch.from_numpy(chips[i:i + bs]), torch.from_numpy(side[i:i + bs]))
        for k, v in o.items():
            out.setdefault(k, []).append(v.numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def bench(path):
    if not path or not os.path.exists(path):
        return {}
    out = {}
    for line in open(path):
        m = re.match(r"BenchmarkRun/(\S+?)(-\d+)?\s+\d+\s+([\d.]+) ns/op", line)
        if m:
            out[m.group(1)] = dict(ns_per_chip=float(m.group(3)))
    return out


def main():
    a = parse()
    torch.set_num_threads(a.threads)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    train = data.Dump(a.train)
    test = data.Dump(a.test)
    _, va = train.time_split(0.75)
    tm = test.meta
    y = test.noise
    modes = tm["mode"].to_numpy()
    kinds = tm["noise_kind"].to_numpy()
    res = dict(train=os.path.abspath(a.train), test=os.path.abspath(a.test), created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               counts=dict(test_rows=len(tm), test_noise=int(y.sum()), by_mode={m: dict(true=int(((modes == m) & ~y).sum()), noise=int(((modes == m) & y).sum())) for m in sorted(set(modes))},
                           by_kind={k: int(((kinds == k) & y).sum()) for k in sorted(set(kinds[y]))}))
    # Scores of noise on the test, and on the held-out part of the train dump.
    scores, scores_va, classes = {}, {}, {}
    nets = {}
    for spec_ in a.models.split(","):
        name, folder = spec_.split("=")
        net, info = load_net(folder)
        nets[name] = (net, info)
        side = test.side
        side_va = train.side[va]
        if info["variant"] == "aspect":
            # Noise scores with the tracker's aspect as the training mix draws it.
            side = np.concatenate([test.side, data.tracker_aspect(tm["aspect_true"].to_numpy(float), np.random.default_rng(11))], 1)
            side_va = np.concatenate([side_va, data.tracker_aspect(train.meta["aspect_true"].to_numpy(float)[va], np.random.default_rng(12))], 1)
        o = run_net(net, test.chips, side)
        ov = run_net(net, train.chips[va], side_va)
        if name not in a.skip_noise.split(","):
            scores[name], scores_va[name] = o["noise_logit"], ov["noise_logit"]
        classes[name] = o["class_prob"]
        nets[name] = (net, info, o)
        print(f"{name}: ran in {time.time() - t0:.0f} s", flush=True)
    names = nets[next(iter(nets))][1]["groups"]
    bfolder = a.baselines
    if not os.path.exists(os.path.join(bfolder, "models.pkl")):
        baselines.fit(a.train, bfolder)
    bm = baselines.load(bfolder)
    assert bm["groups"] == names, (bm["groups"], names)
    groups = data.Groups(train.meta, train.time_split(0.75)[0])
    assert groups.names == names
    lab = groups.labels(tm)
    crows = np.where(lab >= 0)[0]
    bp = baselines.predict(bm, test, class_rows=crows)
    bpv_full = baselines.predict(bm, train, rows=va)
    for k in ("gbt", "lr"):
        scores[k], scores_va[k] = bp[k]["noise"], bpv_full[k]["noise"]
        full = np.zeros((len(tm), len(names)))
        full[crows] = bp[k]["cls"]
        classes[k] = full
    scores["snr"], scores_va["snr"] = -tm["snr"].to_numpy(float), -train.meta["snr"].to_numpy(float)[va]
    sc = os.path.join(a.test, "scores.npy")
    if os.path.exists(sc):
        s = np.load(sc)
        s_tr = np.load(os.path.join(a.train, "scores.npy"))
        scores["rules"], scores_va["rules"] = s[:, 0], s_tr[va, 0]
    print(f"baselines in {time.time() - t0:.0f} s", flush=True)

    # Noise.
    nz = dict(models=list(scores), overall={}, by_mode={}, by_kind={}, honest={})
    for k, s in scores.items():
        nz["overall"][k] = noise_block(s, y)
        for md in sorted(set(modes)):
            m = modes == md
            nz["by_mode"].setdefault(md, {})[k] = noise_block(s[m], y[m])
        for kd in sorted(set(kinds[y])):
            # Noise of one kind against all true detections of the modes it comes in.
            ms = set(modes[y & (kinds == kd)])
            m = (y & (kinds == kd)) | (~y & np.isin(modes, list(ms)))
            nz["by_kind"].setdefault(kd, {})[k] = noise_block(s[m], y[m])
        # Thresholds set on the held-out part of the train dump, used on the test.
        yv = train.noise[va]
        rows = []
        for q in DROPS:
            if yv.sum() == 0:
                break
            thr = np.quantile(scores_va[k][yv], 1 - q, method="lower")
            rows.append(dict(drop_on_train=q, threshold=r(float(thr), 6), dropped=r(float((s[y] >= thr).mean()), 6), lost=r(float((s[~y] >= thr).mean()), 6)))
        nz["honest"][k] = rows
    shift = float(np.log(max(y.mean(), 1e-9) / max(1 - y.mean(), 1e-9)))
    nz["reliability"] = {}
    for k in [k for k in nets if k in scores]:
        nz["reliability"][k] = dict(at_test_mix=reliability(scores[k], y.astype(float), shift), at_even_odds=reliability(scores[k], y.astype(float), 0.0))
    res["noise"] = nz

    # Classes.
    res["class"] = dict(names=names, models={k: class_block(p, lab, names, modes) for k, p in classes.items()})

    # Length.
    truth = tm["length"].to_numpy(float)
    aspect = tm["aspect_true"].to_numpy(float)
    true_rows = ~y
    L = dict(models={})
    for k, (net, info, o) in nets.items():
        t = true_rows
        L["models"][k] = length_block(o["log_length"][t], o["log_length_var"][t], truth[t], aspect[t], modes[t])
        if info["variant"] == "aspect":
            for sig in (5, 20, 45):
                side = np.concatenate([test.side, data.aspect_inputs(aspect + rng.normal(0, sig, len(aspect)), np.full(len(aspect), sig), np.isfinite(aspect))], 1)
                oo = run_net(net, test.chips[t], side[t])
                L["models"][f"{k} (aspect sigma {sig})"] = length_block(oo["log_length"], oo["log_length_var"], truth[t], aspect[t], modes[t])
            side = np.concatenate([test.side, data.aspect_inputs(aspect, 90, np.zeros(len(aspect), bool))], 1)
            oo = run_net(net, test.chips[t], side[t])
            L["models"][f"{k} (no aspect)"] = length_block(oo["log_length"], oo["log_length_var"], truth[t], aspect[t], modes[t])
    la = os.path.join(a.test, "length_true_aspect.npy")
    if os.path.exists(la):
        v = np.load(la)
        mu = np.log(np.clip(v[:, 0], 0.1, None))
        var = (v[:, 1] / np.clip(v[:, 0], 0.1, None)) ** 2
        L["models"]["classical (true aspect)"] = length_block(mu[true_rows], var[true_rows], truth[true_rows], aspect[true_rows], modes[true_rows])
    res["length"] = L

    # Embedding.
    same, diff = pairs(tm, lab, rng)
    E = dict(n_same=int(len(same)), n_diff=int(len(diff)), models={})
    for k, (net, info, o) in nets.items():
        e = o["embedding"]
        ds = 1 - (e[same[:, 0]] * e[same[:, 1]]).sum(1)
        dd = 1 - (e[diff[:, 0]] * e[diff[:, 1]]).sum(1)
        E["models"][k] = pair_block(ds, dd, same, diff, tm)
    # What simple measures give: RCS alone, and all classical features.
    rcs = tm["rcs"].to_numpy(float)
    E["models"]["rcs difference"] = pair_block(np.abs(rcs[same[:, 0]] - rcs[same[:, 1]]), np.abs(rcs[diff[:, 0]] - rcs[diff[:, 1]]), same, diff, tm)
    X = np.concatenate([test.feats, test.side], 1).astype(float)
    mu_, sd_ = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6
    Z = np.nan_to_num((X - mu_) / sd_)
    E["models"]["classical features"] = pair_block(np.linalg.norm(Z[same[:, 0]] - Z[same[:, 1]], axis=1), np.linalg.norm(Z[diff[:, 0]] - Z[diff[:, 1]], axis=1), same, diff, tm)
    k0 = next(iter(nets))
    o = nets[k0][2]
    ll, lv = o["log_length"], o["log_length_var"]
    E["models"][f"{k0} length"] = pair_block(np.abs(ll[same[:, 0]] - ll[same[:, 1]]) / np.sqrt(lv[same[:, 0]] + lv[same[:, 1]]),
                                             np.abs(ll[diff[:, 0]] - ll[diff[:, 1]]) / np.sqrt(lv[diff[:, 0]] + lv[diff[:, 1]]), same, diff, tm)
    res["embed"] = E

    # Models and CPU.
    b = bench(a.bench)
    res["models"] = {}
    for k, (net, info, o) in nets.items():
        ex = {}
        folder = [s.split("=")[1] for s in a.models.split(",") if s.split("=")[0] == k][0]
        ep = os.path.join(folder, f"export-{k}.json")
        if os.path.exists(ep):
            ex = json.load(open(ep))
        res["models"][k] = dict(variant=info["variant"], params=info["params"], temperature=r(info["temperature"]), class_temperature=r(info["class_temperature"]),
                                train_seconds=info["seconds"], epochs=len(info["history"]), best_epoch=int(np.argmin([h["score"] for h in info["history"]])) + 1,
                                side_names=info["side_names"], trained_on=info["data"], export=ex, go=b.get(k, {}))
    res["baselines"] = json.load(open(os.path.join(bfolder, "info.json")))
    res["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.o)), exist_ok=True)
    json.dump(res, open(a.o, "w"), indent=1)
    print(f"wrote {a.o} in {time.time() - t0:.0f} s")
    summary(res)


def summary(res):
    print("noise AUC / true lost at 99 % noise dropped:")
    for k, v in res["noise"]["overall"].items():
        if v:
            print(f"  {k:12s} auc {v['auc']:.5f}  lost@99% {v['ops'][1]['lost'] if v['ops'][1] else None}")
    print("class top1 / coarse:")
    for k, v in res["class"]["models"].items():
        if v:
            print(f"  {k:12s} {v['top1']:.3f} / {v['coarse']:.3f}")
    print("length median |log err| / cover1 / cover2:")
    for k, v in res["length"]["models"].items():
        o = v["overall"]
        if o:
            print(f"  {k:32s} {o['median_abs']:.3f} {o['cover1']:.3f} {o['cover2']:.3f}")
    print("embedding AUC same vs other entity of its class:")
    for k, v in res["embed"]["models"].items():
        print(f"  {k:24s} {v['overall']['auc']:.3f}")


if __name__ == "__main__":
    main()
