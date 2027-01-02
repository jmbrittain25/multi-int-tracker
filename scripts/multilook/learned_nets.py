"""The learned multi-look nets: a small 1D CNN that reads one look (its chip and
its numbers), and either heads on each look alone (Single) or attention over
the set of looks (SetNet). internal/hrr/setnet runs the same nets in Go, so
every layer here is plain: Conv1d, Linear, ReLU, LayerNorm and attention
written out by hand.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import CELLS, CHANNELS, NSCALAR

NCLASS = 26
D = 64  # width of a look's token
HEADS = 4
FF = 128
LAYERS = 2
EMBED = 32


class Encoder(nn.Module):
    """One look: chip (CHANNELS x CELLS) and numbers (NSCALAR) to a token of D."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(NSCALAR))
        self.register_buffer("sd", torch.ones(NSCALAR))
        self.c1 = nn.Conv1d(CHANNELS, 16, 5, padding=2)
        self.c2 = nn.Conv1d(16, 32, 5, stride=2, padding=2)
        self.c3 = nn.Conv1d(32, 32, 5, stride=2, padding=2)
        self.c4 = nn.Conv1d(32, 32, 3, stride=2, padding=1)
        self.f1 = nn.Linear(32 * (CELLS // 8) + NSCALAR, 96)
        self.f2 = nn.Linear(96, D)

    def forward(self, chips, scalars):
        x = F.relu(self.c1(chips))
        x = F.relu(self.c2(x))
        x = F.relu(self.c3(x))
        x = F.relu(self.c4(x))
        s = (scalars - self.mu) / self.sd
        x = torch.cat([x.flatten(1), s], 1)
        return self.f2(F.relu(self.f1(x)))


class Single(nn.Module):
    """Heads on each look alone: class logits, log length and width with their
    log variances, and the logit of noise."""

    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.h = nn.Linear(D, D)
        self.cls = nn.Linear(D, NCLASS)
        self.reg = nn.Linear(D, 4)  # mean log L, log var, mean log W, log var
        self.noise = nn.Linear(D, 1)

    def forward(self, chips, scalars):
        x = F.relu(self.h(F.relu(self.enc(chips, scalars))))
        return self.cls(x), self.reg(x), self.noise(x)[:, 0]


class Block(nn.Module):
    """A Transformer encoder layer, normalised before each part."""

    def __init__(self):
        super().__init__()
        self.n1 = nn.LayerNorm(D)
        self.q = nn.Linear(D, D)
        self.k = nn.Linear(D, D)
        self.v = nn.Linear(D, D)
        self.o = nn.Linear(D, D)
        self.n2 = nn.LayerNorm(D)
        self.f1 = nn.Linear(D, FF)
        self.f2 = nn.Linear(FF, D)

    def forward(self, x, bias):
        # x: B x N x D; bias: B x 1 x 1 x N, 0 or -inf for padding
        B, N, _ = x.shape
        y = self.n1(x)
        dk = D // HEADS
        q = self.q(y).view(B, N, HEADS, dk).transpose(1, 2)
        k = self.k(y).view(B, N, HEADS, dk).transpose(1, 2)
        v = self.v(y).view(B, N, HEADS, dk).transpose(1, 2)
        a = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(dk) + bias
        a = torch.softmax(a, -1)
        y = torch.matmul(a, v).transpose(1, 2).reshape(B, N, D)
        x = x + self.o(y)
        return x + self.f2(F.relu(self.f1(self.n2(x))))


class SetNet(nn.Module):
    """Looks of one entity read together. Each look's token attends to the
    others, so that a look is judged with the rest of the set (noise) and the set
    is summed up as one (class, size, identity)."""

    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.blocks = nn.ModuleList([Block() for _ in range(LAYERS)])
        self.nf = nn.LayerNorm(D)
        self.noise = nn.Linear(D, 1)
        self.pool = nn.Linear(D, 1)
        self.h = nn.Linear(2 * D, 128)
        self.cls = nn.Linear(128, NCLASS)
        self.reg = nn.Linear(128, 4)
        self.emb = nn.Linear(128, EMBED)

    def forward(self, chips, scalars, mask):
        """chips B x N x C x L, scalars B x N x S, mask B x N (True for a look)."""
        B, N = mask.shape
        t = self.enc(chips.reshape(B * N, CHANNELS, CELLS), scalars.reshape(B * N, NSCALAR)).view(B, N, D)
        return self.read(t, mask)

    def read(self, t, mask):
        """The rest, from the tokens of the looks (B x N x D)."""
        B, N = mask.shape
        neg = torch.zeros(B, N, dtype=t.dtype, device=t.device).masked_fill(~mask, float("-inf"))
        bias = neg.view(B, 1, 1, N)
        for b in self.blocks:
            t = b(t, bias)
        t = self.nf(t)
        noise = self.noise(t)[..., 0]
        w = torch.softmax(self.pool(t)[..., 0] + neg, -1)
        mean = torch.einsum("bn,bnd->bd", w, t)
        top = t.masked_fill(~mask[..., None], float("-inf")).max(1).values
        h = F.relu(self.h(torch.cat([mean, top], -1)))
        e = self.emb(h)
        e = e / torch.sqrt((e * e).sum(-1, keepdim=True) + 1e-12)
        return self.cls(h), self.reg(h), e, noise


class SetExport(nn.Module):
    """One set, no padding: chips N x C x L, scalars N x S, for ONNX."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, chips, scalars):
        mask = torch.ones(1, chips.shape[0], dtype=torch.bool)
        c, r, e, n = self.net(chips[None], scalars[None], mask)
        return c[0], r[0], e[0], n[0]
