"""Export a trained learned net: ONNX (opset 17, any number of looks), the net
file that internal/hrr/setnet embeds, and fixtures to check the Go copy.

  python3 scripts/multilook/learned_export.py MODEL.pt NAME OUTDIR

NAME is "learned" (the set net) or "learned-single". Same is fitted here: a
logistic regression on pairs of window groups of seed 3 whose first group is of
an entity held out from training. Fixtures are 200 sets of seed 7 (random
looks of window and truth groups, 1 to 32 of them) with what onnxruntime gives
for them; a few small ones go to internal/hrr/setnet/testdata.
"""
import json
import os
import struct
import sys

import numpy as np
import onnxruntime as ort
import torch
from sklearn.linear_model import LogisticRegression

from data import CELLS, SCALARS, SCALES
from learned_common import SAME_FEATURES, load, pair_features, summarize
from learned_nets import SetExport
from learned_train import load as load_data, split

torch.set_num_threads(2)
HERE = os.path.dirname(os.path.abspath(__file__))
TESTDATA = os.path.join(HERE, "../../internal/hrr/setnet/testdata")


def fit_same(net, kind, prior):
    d, g = load_data(3)
    _, _, g_val = split(d, g)
    pa, pb, same = g["p_a"], g["p_b"], g["p_same"]
    keep = g_val[pa]
    pa, pb, same = pa[keep], pb[keep], same[keep]
    need = np.unique(np.concatenate([pa, pb]))
    gs = g["g_start"]
    sets = [g["g_rows"][gs[i]:gs[i + 1]][:64] for i in need]
    s = summarize(net, kind, prior, d["chips"], d["scalars"], sets)
    where = {int(x): i for i, x in enumerate(need)}
    a = np.array([where[int(x)] for x in pa])
    b = np.array([where[int(x)] for x in pb])
    X = pair_features(kind, s, a, b, prior)
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(X, same)
    npos, nneg = same.sum(), (~same).sum()
    print(f"same: {len(same)} pairs of seed 3 held out ({npos} same), w {lr.coef_[0].round(3)} bias {lr.intercept_[0]:.3f}")
    return {"features": SAME_FEATURES[kind], "w": lr.coef_[0].tolist(), "bias": float(lr.intercept_[0]),
            "prior_log_odds": float(np.log(npos / nneg))}


def write_net(net, kind, prior, same, path, note):
    names = [str(c, "ascii") if isinstance(c, bytes) else str(c) for c in np.load("/home/user/work/dev3.npz")["class_names"]]
    tensors, body = [], []
    for k, v in net.state_dict().items():
        a = v.detach().float().numpy()
        tensors.append({"name": k, "shape": list(a.shape)})
        body.append(a.astype("<f4").tobytes())
    head = {"kind": kind, "classes": names, "prior": [float(p) for p in prior], "scalars": SCALARS, "scales": list(SCALES),
            "cells": CELLS, "same": same, "tensors": tensors, "note": note}
    with open(path, "wb") as f:
        f.write(b"hrr-setnet 1\n")
        f.write(json.dumps(head).encode() + b"\n")
        for b in body:
            f.write(b)
    print("wrote", path, os.path.getsize(path), "bytes")


class SingleExport(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, chips, scalars):
        return self.net(chips, scalars)


def export_onnx(net, kind, path):
    m = SetExport(net) if kind == "set" else SingleExport(net)
    m.eval()
    n = 5
    ex = (torch.randn(n, 6, CELLS), torch.randn(n, len(SCALARS)))
    outs = ["logits", "reg", "embed", "noise"] if kind == "set" else ["logits", "reg", "noise"]
    dyn = {"chips": {0: "looks"}, "scalars": {0: "looks"}}
    if kind == "set":
        dyn["noise"] = {0: "looks"}
    else:
        dyn.update({"logits": {0: "looks"}, "reg": {0: "looks"}, "noise": {0: "looks"}})
    torch.onnx.export(m, ex, path, input_names=["chips", "scalars"], output_names=outs, dynamic_axes=dyn,
                      opset_version=17, dynamo=False)
    print("wrote", path, os.path.getsize(path), "bytes")
    return m


def fixtures(m, kind, onnx_path, out, small, nsets=200):
    d, g = load_data(7)
    chips, scal = d["chips"], d["scalars"]
    rng = np.random.default_rng(11)
    cand = np.flatnonzero(g["g_kind"] != 1)
    gs = g["g_start"]
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    sets, worst = [], 0.0
    for gi in rng.choice(cand, nsets, replace=False):
        rows = g["g_rows"][gs[gi]:gs[gi + 1]]
        k = int(rng.integers(1, min(32, len(rows)) + 1))
        sets.append(np.sort(rng.choice(rows, k, replace=False)))

    def run(rows):
        c, s = chips[rows], scal[rows]
        o = sess.run(None, {"chips": c, "scalars": s})
        with torch.no_grad():
            t = m(torch.from_numpy(c), torch.from_numpy(s))
        for a, b in zip(o, t):
            b = b.numpy()
            rel = np.abs(a - b).max() / max(np.abs(b).max(), 1e-6)
            nonlocal worst
            worst = max(worst, rel)
        return c, s, o

    def write(path, sets):
        with open(path, "wb") as f:
            f.write(b"setnet-fixture 1\n")
            f.write(json.dumps({"kind": kind, "sets": [len(s) for s in sets]}).encode() + b"\n")
            for rows in sets:
                c, s, o = run(rows)
                f.write(c.astype("<f4").tobytes())
                f.write(s.astype("<f4").tobytes())
                for a in o:
                    f.write(np.asarray(a, "<f4").tobytes())
        print("wrote", path, os.path.getsize(path), "bytes")

    write(out, sets)
    write(small, [s[:4] for s in sets[:8]])
    print(f"onnxruntime vs torch, worst relative difference over {len(sets)} sets: {worst:.2e}")


def main(model, name, outdir):
    net, kind, prior = load(model)
    same = fit_same(net, kind, prior)
    os.makedirs(outdir, exist_ok=True)
    note = f"trained on {os.environ.get('TRAIN', 'dev3')} (entities not held out); " + ("set of looks with attention" if kind == "set" else "each look alone")
    write_net(net, kind, prior, same, f"{outdir}/{name}.net", note)
    onnx_path = f"{outdir}/{name}.onnx"
    m = export_onnx(net, kind, onnx_path)
    os.makedirs(TESTDATA, exist_ok=True)
    fixtures(m, kind, onnx_path, f"/home/user/work/learned/{name}-fixture.bin", f"{TESTDATA}/{name}-fixture.bin")





def summary_fixture(model, fixture, netfile, out):
    """What learned_common.summarize gives for the sets of a fixture, and Same
    for each set with the next, as JSON: for the Go test of Summarize and Same."""
    net, kind, prior = load(model)
    with open(netfile, "rb") as f:
        f.readline()
        same = json.loads(f.readline())["same"]
    with open(fixture, "rb") as f:
        f.readline()
        h = json.loads(f.readline())
        chips, scal, sets, at = [], [], [], 0
        for n in h["sets"]:
            chips.append(np.frombuffer(f.read(4 * n * 6 * CELLS), "<f4").reshape(n, 6, CELLS))
            scal.append(np.frombuffer(f.read(4 * n * len(SCALARS)), "<f4").reshape(n, len(SCALARS)))
            f.read(4 * ((26 + 4 + 32 + n) if kind == "set" else (26 * n + 4 * n + n)))
            sets.append(np.arange(at, at + n))
            at += n
    s = summarize(net, kind, prior, np.concatenate(chips), np.concatenate(scal), sets)
    a = np.arange(len(sets) - 1)
    X = pair_features(kind, s, a, a + 1, prior)
    llr = X @ np.array(same["w"]) + same["bias"] - same["prior_log_odds"]
    rows = []
    for i in range(len(sets)):
        rows.append({"class_ll": s["class_ll"][i].tolist(), "log_length": float(s["logl"][i]), "log_length_var": float(s["logl_var"][i]),
                     "log_width": float(s["logw"][i]), "log_width_var": float(s["logw_var"][i]), "noise": s["noise"][i].tolist(),
                     "embedding": None if s["emb"] is None else s["emb"][i].tolist(),
                     "same_next": float(llr[i]) if i < len(llr) else None})
    with open(out, "w") as f:
        json.dump(rows, f)
    print("wrote", out)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary_fixture(*sys.argv[2:6])
    else:
        main(*sys.argv[1:4])
