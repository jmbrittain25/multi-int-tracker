#!/usr/bin/env python3
"""Trains the small CNN on HRR chips of one dump (see data.py).

    nice -n 10 python3 scripts/hrr/train.py -data /home/user/data/hrr/s3 -out /home/user/data/results/learn/models/base

The first 75 % of the recording by time trains, the last 25 % chooses the epoch
and calibrates. -variant aspect also gives the network the tracker's aspect,
simulated as the truth with an error (data.tracker_aspect). Writes model.pt and
info.json to -out.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
from model import Net  # noqa: E402


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("-data", required=True)
    p.add_argument("-out", required=True)
    p.add_argument("-variant", default="base", choices=["base", "aspect"])
    p.add_argument("-epochs", type=int, default=30)
    p.add_argument("-minutes", type=float, default=15, help="stop after this long")
    p.add_argument("-seed", type=int, default=1)
    p.add_argument("-lr", type=float, default=3e-3)
    p.add_argument("-shift", type=int, default=2, help="move chips by up to this many bins while training")
    p.add_argument("-flip", type=float, default=0.0, help="share of chips turned end for end while training")
    p.add_argument("-widths", default="16,32,32")
    p.add_argument("-kernels", default="7,5,3")
    p.add_argument("-hidden", type=int, default=64)
    p.add_argument("-embed", type=int, default=16)
    p.add_argument("-w-class", type=float, default=1.0)
    p.add_argument("-w-length", type=float, default=0.5)
    p.add_argument("-w-embed", type=float, default=0.5)
    p.add_argument("-threads", type=int, default=2)
    return p.parse_args()


def supcon(z, ent, tau=0.1):
    """Supervised contrastive loss: looks of one entity are pulled together, all
    others in the batch pushed away."""
    z = F.normalize(z, dim=1)
    sim = z @ z.T / tau
    n = len(z)
    eye = torch.eye(n, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    pos = (ent[:, None] == ent[None, :]) & ~eye
    logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    have = pos.any(1)
    loss = -(logp * pos).sum(1)[have] / pos.sum(1)[have]
    return loss.mean()


class Sampler:
    """Batches for one step: P entities of a few classes with K looks each (for the
    embedding), more true looks at random, and as many noise looks as true ones,
    the kinds of noise weighted by the square root of their counts."""

    def __init__(self, idx, noise, ent, cls, kinds, rng, P=32, K=4, classes_per=4, extra=64):
        self.rng = rng
        self.true = idx[~noise[idx]]
        self.noise_idx = idx[noise[idx]]
        self.P, self.K, self.cp, self.extra = P, K, classes_per, extra
        by_ent = {}
        for i in self.true:
            if ent[i] >= 0 and cls[i] >= 0:
                by_ent.setdefault(ent[i], []).append(i)
        by_ent = {e: np.array(v) for e, v in by_ent.items() if len(v) >= 2}
        self.by_ent = by_ent
        self.by_cls = {}
        for e, v in by_ent.items():
            self.by_cls.setdefault(cls[v[0]], []).append(e)
        self.cls_list = [c for c, v in self.by_cls.items() if len(v) >= 2] or list(self.by_cls)
        # Noise kinds.
        k = kinds[self.noise_idx] if len(self.noise_idx) else np.array([])
        self.kind_rows = {}
        for u in np.unique(k):
            self.kind_rows[u] = self.noise_idx[k == u]
        w = np.array([math.sqrt(len(v)) for v in self.kind_rows.values()])
        self.kind_p = w / w.sum() if len(w) else w
        self.kind_keys = list(self.kind_rows)

    def steps(self):
        return max(1, len(self.true) // (self.P * self.K + self.extra))

    def batch(self):
        r = self.rng
        pk = []
        cls = r.choice(self.cls_list, size=min(self.cp, len(self.cls_list)), replace=False)
        per = max(1, self.P // len(cls))
        for c in cls:
            ents = self.by_cls[c]
            for e in r.choice(ents, size=min(per, len(ents)), replace=False):
                v = self.by_ent[e]
                pk.extend(r.choice(v, size=self.K, replace=len(v) < self.K))
        pk = np.array(pk)
        extra = r.choice(self.true, size=self.extra)
        n_true = len(pk) + len(extra)
        if self.kind_keys:
            kk = r.choice(len(self.kind_keys), size=n_true, p=self.kind_p)
            nz = np.array([r.choice(self.kind_rows[self.kind_keys[j]]) for j in kk])
        else:
            nz = np.array([], int)
        return pk, np.concatenate([extra, nz]).astype(int)


def shift_chips(x, rng, most, flip):
    if most > 0:
        s = rng.integers(-most, most + 1, len(x))
        out = np.empty_like(x)
        for v in np.unique(s):
            m = s == v
            r = np.roll(x[m], v, axis=1)
            # Bins that come round from the other end take the edge's value.
            if v > 0:
                r[:, :v] = x[m][:, :1]
            elif v < 0:
                r[:, v:] = x[m][:, -1:]
            out[m] = r
        x = out
    if flip > 0:
        m = rng.random(len(x)) < flip
        x[m] = x[m][:, ::-1]
    return x


def fit_temperature(logits, y, w=None, kind="binary"):
    """Temperature that minimises the (weighted) log loss on held-out rows."""
    logits = torch.as_tensor(logits, dtype=torch.float64)
    y = torch.as_tensor(y)
    w = torch.ones(len(y), dtype=torch.float64) if w is None else torch.as_tensor(w, dtype=torch.float64)
    lt = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([lt], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        z = logits / torch.exp(lt)
        if kind == "binary":
            loss = (F.binary_cross_entropy_with_logits(z, y.double(), reduction="none") * w).sum() / w.sum()
        else:
            loss = (F.cross_entropy(z, y, reduction="none") * w).sum() / w.sum()
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(lt).detach())


@torch.no_grad()
def predict(net, chips, side, bs=4096):
    net.eval()
    outs = [[] for _ in range(5)]
    for i in range(0, len(chips), bs):
        o = net(torch.from_numpy(chips[i:i + bs]), torch.from_numpy(side[i:i + bs]))
        for j, v in enumerate(o):
            outs[j].append(v.numpy())
    return [np.concatenate(v) for v in outs]


def auc(score, y):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def balanced_weights(y):
    y = np.asarray(y).astype(bool)
    w = np.where(y, 0.5 / max(y.mean(), 1e-9), 0.5 / max(1 - y.mean(), 1e-9))
    return w


def main():
    a = parse()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    d = data.Dump(a.data)
    tr, va = d.time_split(0.75)
    tr, va = tr[d.finite[tr]], va[d.finite[va]]
    groups = data.Groups(d.meta, tr)
    cls = groups.labels(d.meta)
    ent = data.entity_codes(d.meta)
    noise = d.noise
    loglen = np.log(np.clip(d.meta["length"].to_numpy(float), 0.1, None))
    kinds = d.meta["noise_kind"].to_numpy()
    side = d.side.copy()
    side_names = list(d.side_names())
    if a.variant == "aspect":
        # Fixed per row for validation; new draws each step for training.
        side_va = data.tracker_aspect(d.meta["aspect_true"].to_numpy(float), np.random.default_rng(a.seed + 100))
        side = np.concatenate([side, side_va], 1)
        side_names += data.ASPECT_NAMES
    print(f"{len(d)} rows, train {len(tr)} ({noise[tr].mean():.1%} noise), validate {len(va)}; groups {groups.names}", flush=True)

    net = Net(d.chips.shape[1], side.shape[1], len(groups.names), embed=a.embed,
              widths=[int(x) for x in a.widths.split(",")], kernels=[int(x) for x in a.kernels.split(",")], hidden=a.hidden)
    c = d.chips[tr]
    net.chip_shift.fill_(float(c.mean()))
    net.chip_scale.fill_(float(c.std() + 1e-6))
    net.side_mean.copy_(torch.from_numpy(side[tr].mean(0)))
    net.side_std.copy_(torch.from_numpy(side[tr].std(0) + 1e-3))
    good = tr[~noise[tr] & np.isfinite(loglen[tr])]
    net.len_mean.fill_(float(loglen[good].mean()))
    net.len_std.fill_(float(loglen[good].std() + 1e-3))
    nparams = sum(p.numel() for p in net.parameters())
    print(f"{nparams} parameters", flush=True)

    sampler = Sampler(tr, noise, ent, cls, kinds, rng)
    steps = sampler.steps()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps, pct_start=0.1)
    lm, ls = float(net.len_mean), float(net.len_std)
    best, best_state, history = float("inf"), None, []
    for ep in range(a.epochs):
        net.train()
        tot = np.zeros(5)
        for _ in range(steps):
            pk, rest = sampler.batch()
            rows = np.concatenate([pk, rest])
            x = shift_chips(d.chips[rows].copy(), rng, a.shift, a.flip)
            s = side[rows].copy()
            if a.variant == "aspect":
                s[:, -4:] = data.tracker_aspect(d.meta["aspect_true"].to_numpy(float)[rows], rng)
            nl, cl, mu, lv, e = net(torch.from_numpy(x), torch.from_numpy(s))
            y_noise = torch.from_numpy(noise[rows].astype(np.float32))
            l_noise = F.binary_cross_entropy_with_logits(nl, y_noise)
            c_rows = torch.from_numpy(cls[rows])
            m = c_rows >= 0
            l_cls = F.cross_entropy(cl[m], c_rows[m]) if m.any() else torch.zeros(())
            y_len = torch.from_numpy(((loglen[rows] - lm) / ls).astype(np.float32))
            m = torch.from_numpy(~noise[rows] & np.isfinite(loglen[rows]))
            l_len = (0.5 * (lv[m] + (y_len[m] - mu[m]) ** 2 / torch.exp(lv[m]))).mean() if m.any() else torch.zeros(())
            l_emb = supcon(e[: len(pk)], torch.from_numpy(ent[pk]))
            loss = l_noise + a.w_class * l_cls + a.w_length * l_len + a.w_embed * l_emb
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += [float(v.detach()) for v in (loss, l_noise, l_cls, l_len, l_emb)]
        tot /= steps
        # Validation.
        nl, cl, mu, lv, e = predict(net, d.chips[va], side[va])
        yv = noise[va]
        w = balanced_weights(yv)
        v_noise = float((F.binary_cross_entropy_with_logits(torch.from_numpy(nl), torch.from_numpy(yv.astype(np.float32)), reduction="none").numpy() * w).mean())
        cv = cls[va]
        m = cv >= 0
        v_cls = float(F.cross_entropy(torch.from_numpy(cl[m]), torch.from_numpy(cv[m]))) if m.any() else 0.0
        acc = float((cl[m].argmax(1) == cv[m]).mean()) if m.any() else float("nan")
        yl = (loglen[va] - lm) / ls
        m = ~yv & np.isfinite(yl)
        v_len = float((0.5 * (lv[m] + (yl[m] - mu[m]) ** 2 / np.exp(lv[m]))).mean()) if m.any() else 0.0
        score = v_noise + a.w_class * v_cls + a.w_length * v_len
        h = dict(epoch=ep + 1, train=tot.round(4).tolist(), val_noise=v_noise, val_class=v_cls, val_acc=acc, val_len=v_len,
                 val_auc=auc(nl, yv), score=score, seconds=round(time.time() - t0, 1))
        history.append(h)
        print(json.dumps(h), flush=True)
        if score < best:
            best = score
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        if time.time() - t0 > a.minutes * 60:
            print("out of time", flush=True)
            break
    net.load_state_dict(best_state)
    # Calibrate on the held-out part: noise at even odds (both labels weighted
    # alike), classes on true detections.
    nl, cl, mu, lv, e = predict(net, d.chips[va], side[va])
    yv = noise[va]
    T = fit_temperature(nl, yv, balanced_weights(yv)) if len(np.unique(yv)) == 2 else 1.0
    m = cls[va] >= 0
    Tc = fit_temperature(cl[m], cls[va][m], kind="multi") if m.sum() > 10 else 1.0
    net.noise_temp.fill_(T)
    net.class_temp.fill_(Tc)
    print(f"temperatures: noise {T:.3f}, class {Tc:.3f}", flush=True)
    torch.save(dict(state=net.state_dict(), config=net.config()), os.path.join(a.out, "model.pt"))
    info = dict(variant=a.variant, data=os.path.abspath(a.data), args=vars(a), groups=groups.names,
                group_members=groups.describe(d.meta.iloc[tr]), side_names=side_names, params=nparams,
                temperature=T, class_temperature=Tc, history=history, train_rows=len(tr), validate_rows=len(va),
                train_noise_share=float(noise[tr].mean()), seconds=round(time.time() - t0, 1),
                chip_version=d.feat_info.get("chip_version", ""))
    json.dump(info, open(os.path.join(a.out, "info.json"), "w"), indent=1)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
