"""Calibrate the variance of length and width of a trained net on the groups
of seed 3 whose entities were held out from training, and write the net with
it (the scale goes into the bias of the log variance, so nothing else changes).
Also reports the held-out class accuracy and length error of the net.

  python3 scripts/multilook/learned_calibrate.py IN.pt OUT.pt

IN may be a checkpoint of the end of a run (*.last), whose prior is what it had
seen.
"""
import sys

import numpy as np
import torch

from learned_common import summarize
from learned_nets import Single, SetNet
from learned_train import load as load_data, split

torch.set_num_threads(2)


def main(src, dst):
    ck = torch.load(src, weights_only=False)
    kind = ck.get("kind", "set")
    prior = np.asarray(ck["prior"] if "prior" in ck else np.asarray(ck["seen"]) / np.sum(ck["seen"]), float)
    net = Single() if kind == "single" else SetNet()
    net.load_state_dict(ck["state"])
    net.eval()
    d, g = load_data(3)
    _, _, g_val = split(d, g)
    gs = g["g_start"]
    sel = np.flatnonzero(g_val & (g["g_entity"] >= 0))
    sets = [g["g_rows"][gs[i]:gs[i + 1]] for i in sel]
    s = summarize(net, kind, prior, d["chips"], d["scalars"], sets)
    ent = g["g_entity"][sel]
    cls = d["entity_class"][ent]
    fix = {}
    for key, true, idx in (("logl", d["entity_length_m"], 1), ("logw", d["entity_width_m"], 3)):
        y = np.log(true[ent])
        z2 = (s[key] - y) ** 2 / s[key + "_var"]
        ok = np.isfinite(z2)
        scale = float(np.median(z2[ok]) / 0.4549)  # the median of chi-square with one degree
        fix[key] = scale
        with torch.no_grad():
            net.reg.bias[idx] += float(np.log(scale))
        err = np.abs(np.exp(s[key]) - true[ent]) / true[ent]
        print(f"{key}: variance times {scale:.3f}; held-out median relative error {np.nanmedian(err):.3f}")
    for k, nm in enumerate(["truth", "pass", "window"]):
        m = g["g_kind"][sel] == k
        top = np.argmax(s["class_ll"][m] + np.log(prior), 1)
        print(f"{nm}: held-out class top1 (training prior) {np.mean(top == cls[m]):.3f} over {m.sum()} groups")
    torch.save({"state": net.state_dict(), "prior": prior.tolist(), "kind": kind, "var_scale": fix, "from": src}, dst)
    print("wrote", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
