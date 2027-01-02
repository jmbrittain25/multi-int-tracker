"""What the learned extractors give for groups of looks, in Python, as
internal/hrr/setnet gives it in Go: summaries (class log likelihoods less the
prior of training, length, width, embedding, noise of each look) and the
features of a pair that Same reads.
"""
import numpy as np
import torch

from learned_nets import NCLASS, Single, SetNet

SAME_FEATURES = {"set": ["cos", "class", "dlen", "dwid"], "single": ["class", "dlen", "dwid"]}


def load(path):
    ck = torch.load(path, weights_only=False)
    net = Single() if ck["kind"] == "single" else SetNet()
    net.load_state_dict(ck["state"])
    net.eval()
    return net, ck["kind"], np.asarray(ck["prior"], np.float64)


def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def lse(x):
    m = x.max(-1, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))[..., 0]


def summarize(net, kind, prior, chips, scal, sets, batch=256):
    """sets: a list of arrays of rows into chips and scal. Returns a dict of
    arrays, one entry per set (noise: a list of arrays)."""
    lp = np.log(np.maximum(prior, 1e-9))
    G = len(sets)
    out = dict(class_ll=np.zeros((G, NCLASS)), logl=np.full(G, np.nan), logl_var=np.full(G, np.nan),
               logw=np.full(G, np.nan), logw_var=np.full(G, np.nan), emb=None, noise=[None] * G)
    with torch.no_grad():
        if kind == "single":
            rows = np.unique(np.concatenate(sets))
            where = np.full(len(chips), -1)
            where[rows] = np.arange(len(rows))
            lc, rg, nz = [], [], []
            for i in range(0, len(rows), 4096):
                r = rows[i:i + 4096]
                c, g, n = net(torch.from_numpy(chips[r]), torch.from_numpy(scal[r]))
                lc.append(c.double().numpy()), rg.append(g.double().numpy()), nz.append(n.double().numpy())
            lc, rg, nz = np.concatenate(lc), np.concatenate(rg), np.concatenate(nz)
            ll = log_softmax(lc) - lp
            pn = 1 / (1 + np.exp(-nz))
            lv1, lv3 = np.exp(-np.clip(rg[:, 1], -8, 6)), np.exp(-np.clip(rg[:, 3], -8, 6))
            for gi, s in enumerate(sets):
                k = where[s]
                w = 1 - pn[k]
                out["noise"][gi] = pn[k]
                out["class_ll"][gi] = (w[:, None] * ll[k]).sum(0)
                a, b = w * lv1[k], w * lv3[k]
                if a.sum() > 0 and b.sum() > 0:
                    out["logl"][gi], out["logl_var"][gi] = (a * rg[k, 0]).sum() / a.sum(), 1 / a.sum()
                    out["logw"][gi], out["logw_var"][gi] = (b * rg[k, 2]).sum() / b.sum(), 1 / b.sum()
        else:
            emb = np.zeros((G, 32))
            order = np.argsort([len(s) for s in sets], kind="stable")
            for i in range(0, G, batch):
                idx = order[i:i + batch]
                N = max(len(sets[j]) for j in idx)
                B = len(idx)
                ch = np.zeros((B, N) + chips.shape[1:], np.float32)
                sc = np.zeros((B, N, scal.shape[1]), np.float32)
                m = np.zeros((B, N), bool)
                for b, j in enumerate(idx):
                    n = len(sets[j])
                    ch[b, :n], sc[b, :n], m[b, :n] = chips[sets[j]], scal[sets[j]], True
                c, g, e, nz = net(torch.from_numpy(ch), torch.from_numpy(sc), torch.from_numpy(m))
                c, g, e, nz = c.double().numpy(), g.double().numpy(), e.double().numpy(), nz.double().numpy()
                out["class_ll"][idx] = log_softmax(c) - lp
                out["logl"][idx], out["logl_var"][idx] = g[:, 0], np.exp(np.clip(g[:, 1], -8, 6))
                out["logw"][idx], out["logw_var"][idx] = g[:, 2], np.exp(np.clip(g[:, 3], -8, 6))
                emb[idx] = e
                for b, j in enumerate(idx):
                    out["noise"][j] = 1 / (1 + np.exp(-nz[b, :len(sets[j])]))
            out["emb"] = emb
    return out


def pair_features(kind, s, a, b, prior):
    """The features that Same reads, for pairs of sets a[i], b[i] of summaries s."""
    lp = np.log(np.maximum(prior, 1e-9))
    f = []
    for name in SAME_FEATURES[kind]:
        if name == "cos":
            f.append((s["emb"][a] * s["emb"][b]).sum(1))
        elif name == "class":
            A, B = s["class_ll"][a], s["class_ll"][b]
            f.append(lse(A + B + lp) - lse(A + lp) - lse(B + lp))
        else:
            k = "logl" if name == "dlen" else "logw"
            d = s[k][a] - s[k][b]
            v = d * d / (s[k + "_var"][a] + s[k + "_var"][b])
            f.append(np.nan_to_num(v, nan=0.0))
    return np.stack(f, 1)
