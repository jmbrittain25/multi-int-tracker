#!/usr/bin/env python3
"""Writes a trained model in the two forms that run it outside Python.

    python3 scripts/hrr/export.py -model <folder of train.py> -name cnn -golden <dump folder>

to internal/hrr/models/:
    <name>.onnx   for ONNX Runtime (C++): inputs chip [B, 1, C] and side [B, S],
                  float32; outputs named in model.OUTPUT_NAMES
    <name>.hnn    for Go (internal/hrr/nn): "HRRNN1\\n", a little-endian uint32
                  length of a JSON header, the header, zero bytes to a multiple
                  of 4, then the weights as little-endian float32; the header
                  names each op and where its weights lie (offset and shape, in
                  floats)
and, with -golden, internal/hrr/nn/testdata/golden-<name>.json: about 20 chips of
that dump with what ONNX Runtime gives for them, which the Go test must match.

Checks the ONNX file with onnx.checker and compares ONNX Runtime with torch.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import warnings

import numpy as np
import onnx
import onnxruntime as ort
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
from model import OUTPUT_NAMES, Net, Plain, spec  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
MAGIC = b"HRRNN1\n"
OPSET = 17


def load(folder):
    ck = torch.load(os.path.join(folder, "model.pt"), weights_only=False)
    c = ck["config"]
    net = Net(c["chip_len"], c["side_len"], c["n_classes"], embed=c["embed"], widths=c["widths"], kernels=c["kernels"], hidden=c["hidden"])
    net.load_state_dict(ck["state"])
    info = json.load(open(os.path.join(folder, "info.json")))
    return net.eval(), info


def weight_file(sp, info, name):
    blob = []
    size = [0]

    def put(a):
        a = np.ascontiguousarray(a, dtype="<f4")
        off = size[0]
        blob.append(a.ravel())
        size[0] += a.size
        return dict(offset=off, shape=list(a.shape))

    trunk = []
    for op in sp["trunk"]:
        o = {k: v for k, v in op.items() if k not in ("w", "b")}
        if op["op"] == "conv1d":
            o["out"], o["in"], o["k"] = [int(x) for x in op["w"].shape]
            o["w"], o["b"] = put(op["w"]), put(op["b"])
        trunk.append(o)

    def dense(op):
        o = {k: v for k, v in op.items() if k not in ("w", "b", "op")}
        o["out"], o["in"] = [int(x) for x in op["w"].shape]
        o["w"], o["b"] = put(op["w"]), put(op["b"])
        return o

    neck = dense(sp["neck"])
    heads = {k: dense(v) for k, v in sp["heads"].items()}
    header = dict(format=1, name=name, variant=info["variant"], chip_len=sp["chip_len"], chip_version=info.get("chip_version", ""),
                  side_len=sp["side_len"], side_names=info["side_names"], classes=info["groups"], embed_len=int(sp["heads"]["embed"]["w"].shape[0]),
                  noise_temperature=info["temperature"], class_temperature=info["class_temperature"],
                  train_noise_share=info["train_noise_share"], trained_on=info["data"], params=info["params"],
                  trunk=trunk, neck=neck, heads=heads)
    h = json.dumps(header, separators=(",", ":")).encode()
    out = bytearray(MAGIC)
    out += len(h).to_bytes(4, "little")
    out += h
    while len(out) % 4:
        out += b"\0"
    out += np.concatenate(blob).astype("<f4").tobytes()
    return bytes(out), header


def export_onnx(plain, sp, path, meta):
    C, S = sp["chip_len"], sp["side_len"]
    chip = torch.zeros(2, 1, C)
    side = torch.zeros(2, S)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(plain, (chip, side), path, dynamo=False, opset_version=OPSET, input_names=["chip", "side"],
                          output_names=OUTPUT_NAMES, dynamic_axes={n: {0: "batch"} for n in ["chip", "side"] + OUTPUT_NAMES},
                          do_constant_folding=True)
    m = onnx.load(path)
    m.doc_string = "HRR chip CNN of multi-int-tracker: noise probability, coarse class, log length with variance, embedding"
    for k, v in meta.items():
        p = m.metadata_props.add()
        p.key, p.value = k, v if isinstance(v, str) else json.dumps(v)
    onnx.checker.check_model(m, full_check=True)
    onnx.save(m, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-model", required=True)
    p.add_argument("-name", default="cnn")
    p.add_argument("-golden", default="", help="dump whose validation rows give the Go test its inputs")
    p.add_argument("-out", default=os.path.join(REPO, "internal", "hrr", "models"))
    a = p.parse_args()
    torch.set_num_threads(2)
    net, info = load(a.model)
    sp = spec(net)
    plain = Plain(sp).eval()
    os.makedirs(a.out, exist_ok=True)
    blob, header = weight_file(sp, info, a.name)
    wpath = os.path.join(a.out, f"{a.name}.hnn")
    open(wpath, "wb").write(blob)
    version = f"{a.name}-{hashlib.sha256(blob).hexdigest()[:12]}"
    meta = dict(version=version, chip_version=info.get("chip_version", ""), chip_len=str(sp["chip_len"]), side_names=info["side_names"],
                classes=info["groups"], variant=info["variant"], noise_logit="calibrated at even odds; add ln(noise per true detection) for a prior",
                trained_on=info["data"])
    opath = os.path.join(a.out, f"{a.name}.onnx")
    export_onnx(plain, sp, opath, meta)
    print(f"wrote {wpath} ({len(blob)} bytes) and {opath} ({os.path.getsize(opath)} bytes); version {version}")

    # Check: torch (training form), torch (plain form) and ONNX Runtime agree.
    rng = np.random.default_rng(0)
    if a.golden:
        d = data.Dump(a.golden)
        _, va = d.time_split(0.75)
        va = va[d.finite[va]]
        nz = va[d.noise[va]]
        tr = va[~d.noise[va]]
        pick = np.concatenate([rng.choice(nz, min(6, len(nz)), replace=False), rng.choice(tr, 20 - min(6, len(nz)), replace=False)])
        chips = d.chips[pick]
        side = d.side[pick]
        if info["variant"] == "aspect":
            side = np.concatenate([side, data.tracker_aspect(d.meta["aspect_true"].to_numpy(float)[pick], rng)], 1)
        ids = d.meta["id"].to_numpy()[pick].tolist()
        big = d.chips[va[:2000]]
        bside = d.side[va[:2000]]
        if info["variant"] == "aspect":
            bside = np.concatenate([bside, data.tracker_aspect(d.meta["aspect_true"].to_numpy(float)[va[:2000]], rng)], 1)
    else:
        chips = rng.normal(0, 1, (20, sp["chip_len"])).astype(np.float32)
        side = rng.normal(0, 1, (20, sp["side_len"])).astype(np.float32)
        ids = [f"random{i}" for i in range(20)]
        big, bside = chips, side
    sess = ort.InferenceSession(opath, providers=["CPUExecutionProvider"])
    ref = net.infer(torch.from_numpy(big), torch.from_numpy(bside))
    got = sess.run(None, {"chip": big[:, None, :], "side": bside})
    pl = plain(torch.from_numpy(big[:, None, :]), torch.from_numpy(bside))
    worst = {}
    for k, g, q in zip(OUTPUT_NAMES, got, pl):
        r = ref[k].numpy()
        worst[k] = [float(np.abs(g - r).max()), float(np.abs(g - q.numpy()).max())]
    print("largest difference, ONNX Runtime against torch (training form, plain form):", json.dumps(worst))
    bad = {k: v for k, v in worst.items() if v[0] > 1e-3 or v[1] > 1e-4}
    if bad:
        raise SystemExit(f"ONNX does not match torch: {bad}")
    # Speed of ONNX Runtime on one thread, one chip at a time, for the report.
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = 1, 1
    s1 = ort.InferenceSession(opath, so, providers=["CPUExecutionProvider"])
    one = {"chip": big[:1, None, :], "side": bside[:1]}
    for _ in range(50):
        s1.run(None, one)
    n, t = 0, time.perf_counter()
    while time.perf_counter() - t < 1.0:
        s1.run(None, one)
        n += 1
    ort_us = (time.perf_counter() - t) / n * 1e6
    print(f"ONNX Runtime, one thread, one chip: {ort_us:.0f} µs")
    out = sess.run(None, {"chip": chips[:, None, :], "side": side})
    golden = dict(model=f"{a.name}.hnn", version=version, ids=ids, chips=chips.tolist(), side=side.tolist(),
                  outputs={k: v.tolist() for k, v in zip(OUTPUT_NAMES, out)})
    gdir = os.path.join(REPO, "internal", "hrr", "nn", "testdata")
    os.makedirs(gdir, exist_ok=True)
    json.dump(golden, open(os.path.join(gdir, f"golden-{a.name}.json"), "w"))
    json.dump(dict(version=version, onnx_bytes=os.path.getsize(opath), hnn_bytes=len(blob), ort_us_one_thread=ort_us, check=worst,
                   params=info["params"]), open(os.path.join(a.model, f"export-{a.name}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
