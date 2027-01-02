"""The small 1D CNN on HRR chips, and its plain form for export.

Net is what trains: convolutions with batch norm on the chip, pooled, joined with
the side inputs, one dense layer, then four heads:

    noise   one logit: is this detection noise (no entity)?
    class   logits of the coarse classes
    length  log length of the entity and the log of its variance
    embed   a short vector, unit length, near for looks of the same entity

Plain is the same network after training, in the form that Go, ONNX and C++
run: batch norm folded into the convolutions, the scaling of inputs and outputs
folded into the dense layers, temperature applied. spec() lists its ops; both the
Go weight file and the ONNX graph are made from that list, so they cannot
differ.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOGVAR_MIN, LOGVAR_MAX = -7.0, 3.0


class Net(nn.Module):
    def __init__(self, chip_len, side_len, n_classes, embed=16, widths=(16, 32, 32), kernels=(7, 5, 3), hidden=64):
        super().__init__()
        self.chip_len, self.side_len, self.n_classes, self.embed_len = chip_len, side_len, n_classes, embed
        self.widths, self.kernels, self.hidden = tuple(widths), tuple(kernels), hidden
        # Scaling of the inputs, set from the training data.
        self.register_buffer("chip_shift", torch.zeros(()))
        self.register_buffer("chip_scale", torch.ones(()))
        self.register_buffer("side_mean", torch.zeros(side_len))
        self.register_buffer("side_std", torch.ones(side_len))
        self.register_buffer("len_mean", torch.zeros(()))
        self.register_buffer("len_std", torch.ones(()))
        self.register_buffer("noise_temp", torch.ones(()))
        self.register_buffer("class_temp", torch.ones(()))
        layers = []
        c_in = 1
        for i, (w, k) in enumerate(zip(widths, kernels)):
            layers += [nn.Conv1d(c_in, w, k, padding=k // 2, bias=False), nn.BatchNorm1d(w), nn.ReLU()]
            if i < len(widths) - 1:
                layers.append(nn.MaxPool1d(2))
            c_in = w
        self.trunk = nn.Sequential(*layers)
        self.neck = nn.Linear(2 * c_in + side_len, hidden)
        self.noise = nn.Linear(hidden, 1)
        self.cls = nn.Linear(hidden, n_classes)
        self.length = nn.Linear(hidden, 2)
        self.emb = nn.Linear(hidden, embed)
        self.drop = nn.Dropout(0.1)

    def config(self):
        return dict(chip_len=self.chip_len, side_len=self.side_len, n_classes=self.n_classes, embed=self.embed_len,
                    widths=list(self.widths), kernels=list(self.kernels), hidden=self.hidden)

    def forward(self, chip, side):
        """Raw outputs in training scale: noise logit, class logits, standardised
        log length and its log variance, embedding before normalising."""
        x = (chip.unsqueeze(1) - self.chip_shift) / self.chip_scale
        x = self.trunk(x)
        x = torch.cat([x.mean(2), x.amax(2)], 1)
        s = (side - self.side_mean) / self.side_std
        h = F.relu(self.neck(torch.cat([x, s], 1)))
        h = self.drop(h)
        ln = self.length(h)
        return self.noise(h).squeeze(1), self.cls(h), ln[:, 0], ln[:, 1].clamp(LOGVAR_MIN, LOGVAR_MAX), self.emb(h)

    @torch.no_grad()
    def infer(self, chip, side):
        """What Plain gives, from the training form: for checks."""
        nl, cl, mu, lv, e = self.forward(chip, side)
        nl = nl / self.noise_temp
        return dict(noise_logit=nl, noise_prob=torch.sigmoid(nl), class_prob=torch.softmax(cl / self.class_temp, 1),
                    log_length=mu * self.len_std + self.len_mean, log_length_var=torch.exp(lv) * self.len_std ** 2,
                    embedding=F.normalize(e, dim=1))


def _fold_conv_bn(conv, bn):
    w = conv.weight.detach().double()
    b = torch.zeros(w.shape[0], dtype=torch.float64) if conv.bias is None else conv.bias.detach().double()
    g = bn.weight.detach().double() / torch.sqrt(bn.running_var.detach().double() + bn.eps)
    w = w * g[:, None, None]
    b = (b - bn.running_mean.detach().double()) * g + bn.bias.detach().double()
    return w.float().numpy(), b.float().numpy()


def spec(net):
    """The plain form of a trained Net: a dict of ops with numpy weights."""
    net = net.eval()
    ops = [dict(op="affine", scale=float(1 / net.chip_scale), shift=float(-net.chip_shift / net.chip_scale))]
    mods = list(net.trunk)
    i = 0
    while i < len(mods):
        m = mods[i]
        if isinstance(m, nn.Conv1d):
            bn = mods[i + 1]
            w, b = _fold_conv_bn(m, bn)
            relu = i + 2 < len(mods) and isinstance(mods[i + 2], nn.ReLU)
            ops.append(dict(op="conv1d", w=w, b=b, stride=m.stride[0], pad=m.padding[0], relu=relu))
            i += 3 if relu else 2
            continue
        if isinstance(m, nn.MaxPool1d):
            k = m.kernel_size if isinstance(m.kernel_size, int) else m.kernel_size[0]
            s = m.stride if isinstance(m.stride, int) else m.stride[0]
            ops.append(dict(op="maxpool", k=k, stride=s))
        elif isinstance(m, nn.AvgPool1d):
            ops.append(dict(op="avgpool", k=m.kernel_size[0], stride=m.stride[0]))
        i += 1
    ops.append(dict(op="globalpool"))  # mean of each channel, then max of each channel
    # Neck: fold the scaling of the side inputs into its columns.
    W = net.neck.weight.detach().double().numpy().copy()
    b = net.neck.bias.detach().double().numpy().copy()
    npool = W.shape[1] - net.side_len
    mean = net.side_mean.double().numpy()
    std = net.side_std.double().numpy()
    Ws = W[:, npool:] / std[None, :]
    b = b - Ws @ mean
    W[:, npool:] = Ws
    neck = dict(op="dense", w=W.astype(np.float32), b=b.astype(np.float32), relu=True)
    heads = {}
    T = float(net.noise_temp)
    heads["noise"] = dict(op="dense", w=(net.noise.weight.detach().double().numpy() / T).astype(np.float32),
                          b=(net.noise.bias.detach().double().numpy() / T).astype(np.float32), relu=False)
    Tc = float(net.class_temp)
    heads["class"] = dict(op="dense", w=(net.cls.weight.detach().double().numpy() / Tc).astype(np.float32),
                          b=(net.cls.bias.detach().double().numpy() / Tc).astype(np.float32), relu=False)
    # Length: log length = mean + std * out0; log variance = out1 + 2 log std,
    # kept within the limits that training clamps to.
    Wl = net.length.weight.detach().double().numpy().copy()
    bl = net.length.bias.detach().double().numpy().copy()
    ls, lm = float(net.len_std), float(net.len_mean)
    Wl[0] *= ls
    bl[0] = bl[0] * ls + lm
    bl[1] += 2 * math.log(ls)
    heads["length"] = dict(op="dense", w=Wl.astype(np.float32), b=bl.astype(np.float32), relu=False,
                           logvar_min=LOGVAR_MIN + 2 * math.log(ls), logvar_max=LOGVAR_MAX + 2 * math.log(ls))
    heads["embed"] = dict(op="dense", w=net.emb.weight.detach().float().numpy().copy(),
                          b=net.emb.bias.detach().float().numpy().copy(), relu=False)
    return dict(chip_len=net.chip_len, side_len=net.side_len, trunk=ops, neck=neck, heads=heads)


class Plain(nn.Module):
    """A torch module that runs a spec exactly as Go does; exported to ONNX."""

    def __init__(self, sp):
        super().__init__()
        self.sp = sp
        self.trunk_ops = []
        for j, op in enumerate(sp["trunk"]):
            if op["op"] == "conv1d":
                self.register_buffer(f"w{j}", torch.from_numpy(op["w"]))
                self.register_buffer(f"b{j}", torch.from_numpy(op["b"]))
            self.trunk_ops.append(op)
        for name, op in [("neck", sp["neck"])] + list(sp["heads"].items()):
            self.register_buffer(f"{name}_w", torch.from_numpy(op["w"]))
            self.register_buffer(f"{name}_b", torch.from_numpy(op["b"]))

    def forward(self, chip, side):
        # chip [B, 1, C], side [B, S]
        x = chip
        for j, op in enumerate(self.trunk_ops):
            k = op["op"]
            if k == "affine":
                x = x * op["scale"] + op["shift"]
            elif k == "conv1d":
                x = F.conv1d(x, getattr(self, f"w{j}"), getattr(self, f"b{j}"), stride=op["stride"], padding=op["pad"])
                if op["relu"]:
                    x = F.relu(x)
            elif k == "maxpool":
                x = F.max_pool1d(x, op["k"], op["stride"])
            elif k == "avgpool":
                x = F.avg_pool1d(x, op["k"], op["stride"])
            elif k == "globalpool":
                x = torch.cat([x.mean(2), x.amax(2)], 1)
        h = F.relu(F.linear(torch.cat([x, side], 1), self.neck_w, self.neck_b))
        nl = F.linear(h, self.noise_w, self.noise_b).squeeze(1)
        cp = torch.softmax(F.linear(h, self.class_w, self.class_b), 1)
        ln = F.linear(h, self.length_w, self.length_b)
        lh = self.sp["heads"]["length"]
        lv = ln[:, 1].clamp(lh["logvar_min"], lh["logvar_max"])
        e = F.linear(h, self.embed_w, self.embed_b)
        e = e / torch.sqrt((e * e).sum(1, keepdim=True) + 1e-12)
        return nl, torch.sigmoid(nl), cp, ln[:, 0], torch.exp(lv), e


OUTPUT_NAMES = ["noise_logit", "noise_prob", "class_prob", "log_length", "log_length_var", "embedding"]
