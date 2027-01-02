"""Train the learned multi-look nets on seed 3, holding out a share of its
entities for early stopping. Seed 7 is not read here.

  python3 scripts/multilook/learned_train.py single OUT.pt
  python3 scripts/multilook/learned_train.py set OUT.pt

Inputs are /home/user/work/learned/dev3-looks.npz (data.py) and
/home/user/work/dev3-groups.npz (groups.py); TRAIN names another recording of
seed 3 (n1s3: /home/user/work/learned/n1s3-looks.npz and so on), LEARNED_DIR
and WORK other folders.

Class balance: cars and trucks are most looks, so looks and groups are drawn
with a weight of n^-0.6 for a class seen n times. What the nets then take as the
prior is counted as they train (the classes of what they were taught), and kept
with the weights, so that the extractor gives log posterior minus that prior.

Noise: the tracker keeps few false alarms (42 of 96,000 tracked looks in seed
3), so false alarms that no track took are put into sets at random, with a
random aspect and the course doubt of a look of that set. A few sets are noise
alone.
"""
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from data import CELLS, CHANNELS, NSCALAR
from learned_nets import NCLASS, Single, SetNet

torch.set_num_threads(2)
WORK = os.environ.get("WORK", "/home/user/work")
DIR = os.environ.get("LEARNED_DIR", WORK + "/learned")
MAXSET = 32
BALANCE = -0.6
VAL_SHARE = 0.15


TRAIN = os.environ.get("TRAIN", "dev3")  # the recording to learn from: dev3, n1s3, ...
TEST = os.environ.get("TEST", "dev7")


def load(name=None):
    """The chips of a recording (data.py), its truth and its groups. An int n
    means the default recording of seed n."""
    if name is None or name == 3:
        name = TRAIN
    elif name == 7:
        name = TEST
    d = dict(np.load(f"{DIR}/{name}-looks.npz"))
    z = np.load(f"{WORK}/{name}.npz")
    d["entity_length_m"], d["entity_width_m"] = z["entity_length_m"], z["entity_width_m"]
    g = dict(np.load(f"{WORK}/{name}-groups.npz"))
    return d, g


def split(d, g, seed=42):
    """Validation entities, a share of all, by entity."""
    ne = len(d["entity_class"])
    val_e = np.random.default_rng(seed).random(ne) < VAL_SHARE
    ent = d["entity"]
    row_val = np.where(ent >= 0, val_e[np.maximum(ent, 0)], np.random.default_rng(seed + 1).random(len(ent)) < VAL_SHARE)
    ge = g["g_entity"]
    g_val = np.where(ge >= 0, val_e[np.maximum(ge, 0)], (g["g_key"] % 7) == 0)
    return val_e, row_val, g_val


class Pool:
    """The looks in torch, and how to draw from them."""

    def __init__(self, d, g, row_val, g_val, val, rng):
        self.rng = rng
        self.chips = torch.from_numpy(d["chips"])
        self.scal = torch.from_numpy(d["scalars"])
        self.cls = d["cls"]
        self.noise = d["noise"]
        self.logl, self.logw = d["log_length"], d["log_width"]
        self.entity = d["entity"]
        sel = row_val if val else ~row_val
        self.noise_rows = np.flatnonzero(self.noise & sel)
        # false alarms of each mode: a set only takes those of its own mode
        self.mode = d["mode"]
        self.noise_by_mode = [self.noise_rows[self.mode[self.noise_rows] == m] for m in range(3)]
        usable = d["usable"]
        self.sigmas = d["sigma"][usable & np.isfinite(d["sigma"])]
        # groups
        gs = g["g_start"]
        self.g_rows = [g["g_rows"][gs[i]:gs[i + 1]] for i in range(len(gs) - 1)]
        gsel = g_val if val else ~g_val
        self.groups = np.flatnonzero(gsel)
        ge = g["g_entity"]
        gc = np.where(ge >= 0, d["entity_class"][np.maximum(ge, 0)], -1)
        self.g_cls, self.g_ent, self.g_kind = gc, ge, g["g_kind"]
        self.g_t0, self.g_t1 = g["g_t0"], g["g_t1"]
        cnt = np.bincount(gc[self.groups][gc[self.groups] >= 0], minlength=NCLASS).astype(float)
        w = np.where(gc[self.groups] >= 0, np.maximum(cnt[np.maximum(gc[self.groups], 0)], 1) ** BALANCE, 0.2 * cnt[cnt > 0].min() ** BALANCE)
        self.g_p = w / w.sum()
        # entities with two windows (truth or window groups) that do not overlap
        win = self.groups[(self.g_kind[self.groups] != 1) & (ge[self.groups] >= 0)]
        by_e = {}
        for i in win:
            by_e.setdefault(int(ge[i]), []).append(i)
        self.by_e = {e: np.array(v) for e, v in by_e.items() if len(v) >= 2 and self._apart(v)}
        self.e_by_c = {}
        for e in self.by_e:
            self.e_by_c.setdefault(int(d["entity_class"][e]), []).append(e)
        self.id_classes = np.array([c for c, v in self.e_by_c.items() if len(v) >= 2])
        cc = np.array([len(self.e_by_c[c]) for c in self.id_classes], float)
        self.id_cp = cc ** 0.4 / (cc ** 0.4).sum()

    def _apart(self, gl):
        t0, t1 = self.g_t0[gl], self.g_t1[gl]
        return any(t0[j] > t1[i] or t0[i] > t1[j] for i in range(len(gl)) for j in range(i + 1, len(gl)))

    def pair(self, e):
        gl = self.by_e[e]
        for _ in range(20):
            a, b = self.rng.choice(gl, 2, replace=False)
            if self.g_t0[b] > self.g_t1[a] or self.g_t0[a] > self.g_t1[b]:
                return a, b
        return a, b

    def subset(self, rows, p_sub=0.5):
        rows = np.asarray(rows)
        if len(rows) > 1 and self.rng.random() < p_sub:
            k = int(self.rng.integers(1, len(rows) + 1))
            rows = np.sort(self.rng.choice(rows, k, replace=False))
        if len(rows) > MAXSET:
            rows = np.sort(self.rng.choice(rows, MAXSET, replace=False))
        return rows

    def with_noise(self, rows, p=0.25):
        """Rows, and which of them are drawn-in false alarms."""
        inj = np.zeros(len(rows), bool)
        if self.rng.random() < p and len(rows) < MAXSET:
            k = int(self.rng.integers(1, max(1, len(rows) // 2) + 1))
            k = min(k, MAXSET - len(rows))
            pool = self.noise_by_mode[int(self.mode[rows[0]])]
            if len(pool) == 0:
                return rows, inj
            extra = self.rng.choice(pool, k)
            pos = np.sort(self.rng.choice(len(rows) + k, k, replace=False))
            out = np.zeros(len(rows) + k, np.int64)
            inj = np.zeros(len(rows) + k, bool)
            inj[pos] = True
            out[inj] = extra
            out[~inj] = rows
            rows = out
        return rows, inj

    def look_scalars(self, rows, inj):
        s = self.scal[rows].clone()
        if inj.any():
            k = int(inj.sum())
            a = np.radians(self.rng.uniform(0, 180, k))
            sig = self.rng.choice(self.sigmas, k)
            ii = torch.from_numpy(np.flatnonzero(inj))
            s[ii, 0] = torch.from_numpy(np.sin(a)).float()
            s[ii, 1] = torch.from_numpy(np.cos(a)).float()
            s[ii, 2] = torch.from_numpy(np.minimum(sig, 180) / 90).float()
        return s


def gauss_nll(mu, logvar, y):
    """Gaussian NLL of log sizes; each set counts for at most 8, so that a few
    sets far off do not steer the variance (or the choice of the best net)."""
    logvar = logvar.clamp(-8, 6)
    return (0.5 * (logvar + (y - mu) ** 2 * torch.exp(-logvar))).clamp(max=8.0)


# ---------------------------------------------------------------- single look

def train_single(out, steps=6000, batch=256):
    d, g = load()
    val_e, row_val, g_val = split(d, g)
    rng = np.random.default_rng(0)
    usable = d["usable"] & ~d["noise"] & (d["cls"] >= 0)
    tr_rows = np.flatnonzero(usable & ~row_val)
    va_rows = np.flatnonzero(usable & row_val)
    tr_pool = Pool(d, g, row_val, g_val, False, rng)
    va_pool = Pool(d, g, row_val, g_val, True, np.random.default_rng(1))
    cnt = np.bincount(d["cls"][tr_rows], minlength=NCLASS).astype(float)
    p = np.maximum(cnt[d["cls"][tr_rows]], 1) ** BALANCE
    p /= p.sum()
    net = Single()
    sc = torch.from_numpy(d["scalars"][tr_rows])
    net.enc.mu.copy_(sc.mean(0))
    net.enc.sd.copy_(sc.std(0).clamp_min(1e-3))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.05)
    seen = np.zeros(NCLASS)
    nnoise = batch // 5

    def make(pool, rows, pr, r):
        real = r.choice(rows, batch - nnoise, p=pr)
        nz = r.choice(pool.noise_rows, nnoise)
        allr = np.concatenate([real, nz])
        inj = np.zeros(len(allr), bool)
        inj[len(real):] = True
        pool.rng = r
        s = pool.look_scalars(allr, inj)
        return allr, inj, pool.chips[allr], s

    def loss_of(allr, inj, chips, s):
        lc, reg, nz = net(chips, s)
        y = torch.from_numpy(d["cls"][allr]).long()
        real = torch.from_numpy(~inj)
        lcls = F.cross_entropy(lc[real], y[real])
        ll = torch.from_numpy(d["log_length"][allr]).float()
        lw = torch.from_numpy(d["log_width"][allr]).float()
        lreg = (gauss_nll(reg[real, 0], reg[real, 1], ll[real]) + gauss_nll(reg[real, 2], reg[real, 3], lw[real])).mean()
        lnz = F.binary_cross_entropy_with_logits(nz, torch.from_numpy(inj).float())
        acc = (lc[real].argmax(1) == y[real]).float().mean().item()
        return lcls + 0.5 * lreg + lnz, (lcls.item(), lreg.item(), lnz.item(), acc)

    vr = np.random.default_rng(5)
    vcnt = np.bincount(d["cls"][va_rows], minlength=NCLASS).astype(float)
    vp = np.maximum(vcnt[d["cls"][va_rows]], 1) ** BALANCE
    vp /= vp.sum()
    vbatches = [make(va_pool, va_rows, vp, vr) for _ in range(12)]
    best, best_state, t0 = 1e9, None, time.time()
    for step in range(steps):
        net.train()
        allr, inj, chips, s = make(tr_pool, tr_rows, p, rng)
        seen += np.bincount(d["cls"][allr[~inj]], minlength=NCLASS)
        loss, parts = loss_of(allr, inj, chips, s)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 300 == 299 or step == steps - 1:
            net.eval()
            with torch.no_grad():
                vs = [loss_of(*b) for b in vbatches]
            vl = float(np.mean([v[0].item() for v in vs]))
            vparts = np.mean([v[1] for v in vs], 0)
            print(f"step {step+1} train {loss.item():.3f} {np.round(parts, 3)} val {vl:.3f} {np.round(vparts, 3)} {time.time()-t0:.0f}s", flush=True)
            if vl < best:
                best, best_state = vl, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    torch.save({"state": net.state_dict(), "prior": (seen / seen.sum()).tolist(), "kind": "single", "val_loss": best}, out)
    print("best val", best)


# ---------------------------------------------------------------- set

class SetBatch:
    def __init__(self, pool, n_id=24, n_gen=48, per_class=3):
        self.pool, self.n_id, self.n_gen, self.per_class = pool, n_id, n_gen, per_class

    def draw(self):
        p, r = self.pool, self.pool.rng
        sets = []  # (rows, inj, class, logl, logw, entity, id_index)
        # identity: entities of a few classes, two windows apart each
        ents = []
        while len(ents) < self.n_id:
            c = r.choice(p.id_classes, p=p.id_cp)
            cand = p.e_by_c[int(c)]
            k = min(self.per_class, len(cand), self.n_id - len(ents))
            ents += list(r.choice(cand, k, replace=False))
        for j, e in enumerate(ents):
            for gi in p.pair(e):
                rows = p.subset(p.g_rows[gi], 0.4)
                rows, inj = p.with_noise(rows, 0.2)
                sets.append((rows, inj, p.g_cls[gi], e, j))
        for gi in r.choice(p.groups, self.n_gen, p=p.g_p):
            if r.random() < 0.03:
                k = int(r.integers(1, 9))
                rows = r.choice(p.noise_by_mode[int(r.integers(0, 3))], k)
                sets.append((rows, np.ones(k, bool), -1, -1, -1))
                continue
            rows = p.subset(p.g_rows[gi], 0.5)
            rows, inj = p.with_noise(rows, 0.3)
            sets.append((rows, inj, p.g_cls[gi], p.g_ent[gi], -1))
        return self.tensors(sets)

    def tensors(self, sets):
        p = self.pool
        B = len(sets)
        N = max(len(s[0]) for s in sets)
        mask = torch.zeros(B, N, dtype=torch.bool)
        flat_rows, flat_inj, idx = [], [], []
        for b, s in enumerate(sets):
            n = len(s[0])
            mask[b, :n] = True
            flat_rows.append(s[0])
            flat_inj.append(s[1])
            idx.append(b * N + np.arange(n))
        rows = np.concatenate(flat_rows)
        inj = np.concatenate(flat_inj)
        # a look is noise if it was drawn in, or if it is a false alarm of the tracker
        is_noise = inj | p.noise[rows]
        nz = torch.zeros(B, N)
        nz.view(-1)[torch.from_numpy(np.concatenate(idx))] = torch.from_numpy(is_noise).float()
        cls = torch.tensor([s[2] for s in sets]).long()
        ent = torch.tensor([s[3] for s in sets]).long()
        idj = torch.tensor([s[4] for s in sets]).long()
        ec = np.array([s[3] for s in sets])
        logl = torch.from_numpy(np.where(ec >= 0, np.log(np.maximum(p.entity_length[np.maximum(ec, 0)], 1e-3)), 0.0)).float()
        logw = torch.from_numpy(np.where(ec >= 0, np.log(np.maximum(p.entity_width[np.maximum(ec, 0)], 1e-3)), 0.0)).float()
        return dict(chips=p.chips[rows], scal=p.look_scalars(rows, inj), index=torch.from_numpy(np.concatenate(idx)),
                    mask=mask, noise=nz, cls=cls, ent=ent, idj=idj, logl=logl, logw=logw, B=B, N=N)


def set_loss(net, bt, tau=0.1):
    B, N = bt["B"], bt["N"]
    tok = net.enc(bt["chips"], bt["scal"])
    t = torch.zeros(B * N, tok.shape[1])
    t = t.index_copy(0, bt["index"], tok).view(B, N, -1)
    lc, reg, e, nz = net.read(t, bt["mask"])
    known = bt["cls"] >= 0
    lcls = F.cross_entropy(lc[known], bt["cls"][known])
    lreg = (gauss_nll(reg[known, 0], reg[known, 1], bt["logl"][known]) + gauss_nll(reg[known, 2], reg[known, 3], bt["logw"][known])).mean()
    m = bt["mask"]
    lnz = F.binary_cross_entropy_with_logits(nz[m], bt["noise"][m], pos_weight=torch.tensor(2.0))
    # identity: InfoNCE over the windows of the identity part
    idm = bt["idj"] >= 0
    ei, ej, ee = e[idm], bt["idj"][idm], bt["ent"][idm]
    sim = ei @ ei.T / tau
    eye = torch.eye(len(ei), dtype=torch.bool)
    sim = sim.masked_fill(eye, float("-inf"))
    posm = (ej[:, None] == ej[None, :]) & ~eye
    # other windows of the same entity (none here but in case) are not negatives
    sim = sim.masked_fill((ee[:, None] == ee[None, :]) & ~posm & ~eye, float("-inf"))
    logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    lid = -(logp.masked_fill(~posm, 0).sum(1) / posm.sum(1).clamp_min(1)).mean()
    with torch.no_grad():
        acc = (lc[known].argmax(1) == bt["cls"][known]).float().mean().item()
        top1 = (sim.argmax(1) == torch.where(posm)[1]).float().mean().item() if posm.sum() == len(ei) else float("nan")
    return lcls + 0.5 * lreg + lnz + 0.5 * lid, (lcls.item(), lreg.item(), lnz.item(), lid.item(), acc, top1)


def train_set(out, steps=5000):
    d, g = load()
    val_e, row_val, g_val = split(d, g)
    rng = np.random.default_rng(0)
    tr = Pool(d, g, row_val, g_val, False, rng)
    va = Pool(d, g, row_val, g_val, True, np.random.default_rng(7))
    for pl in (tr, va):
        pl.entity_length, pl.entity_width = d["entity_length_m"], d["entity_width_m"]
    net = SetNet()
    init = os.environ.get("INIT")
    full = os.environ.get("INIT_FULL")
    if full:  # a whole set net to go on teaching, as on a noisier recording
        net.load_state_dict(torch.load(full, weights_only=False)["state"])
    elif init:  # the encoder of a trained single-look net, to start from
        st = torch.load(init, weights_only=False)["state"]
        net.enc.load_state_dict({k[4:]: v for k, v in st.items() if k.startswith("enc.")})
    else:
        usable = d["usable"] & ~row_val
        sc = torch.from_numpy(d["scalars"][usable])
        net.enc.mu.copy_(sc.mean(0))
        net.enc.sd.copy_(sc.std(0).clamp_min(1e-3))
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, total_steps=steps, pct_start=0.05)
    trb, vab = SetBatch(tr), SetBatch(va)
    vbatches = [vab.draw() for _ in range(10)]
    seen = np.zeros(NCLASS)
    best, best_state, t0 = 1e9, None, time.time()
    first = 0
    last = out + ".last"
    if os.path.exists(last):  # go on from where a stopped run left off
        ck = torch.load(last, weights_only=False)
        net.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rng.bit_generator.state = ck["rng"]
        seen, best, first = np.asarray(ck["seen"]), ck["best"], ck["step"]
        print("resumed at step", first, flush=True)
    for step in range(first, steps):
        net.train()
        bt = trb.draw()
        c = bt["cls"].numpy()
        seen += np.bincount(c[c >= 0], minlength=NCLASS)
        loss, parts = set_loss(net, bt)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % 250 == 249 or step == steps - 1:
            net.eval()
            with torch.no_grad():
                vs = [set_loss(net, b) for b in vbatches]
            vl = float(np.mean([v[0].item() for v in vs]))
            vparts = np.nanmean([v[1] for v in vs], 0)
            print(f"step {step+1} train {loss.item():.3f} {np.round(parts, 3)} val {vl:.3f} {np.round(vparts, 3)} {time.time()-t0:.0f}s", flush=True)
            if vl < best:
                best, best_state = vl, {k: v.clone() for k, v in net.state_dict().items()}
                torch.save({"state": best_state, "prior": (seen / seen.sum()).tolist(), "kind": "set", "val_loss": best, "step": step + 1}, out)
            torch.save({"state": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rng.bit_generator.state,
                        "seen": seen.tolist(), "best": best, "step": step + 1}, last)
    print("best val", best)


if __name__ == "__main__":
    kind, out = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else None
    if kind == "single":
        train_single(out, **({"steps": steps} if steps else {}))
    else:
        train_set(out, **({"steps": steps} if steps else {}))
