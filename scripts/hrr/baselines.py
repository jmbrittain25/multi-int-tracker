#!/usr/bin/env python3
"""Two classical models on the features of extract (feats.npy) and the side
inputs, to say what the CNN adds: logistic regression and gradient-boosted trees
(scikit-learn HistGradientBoosting), each for the noise probability and for the
class.

    nice -n 10 python3 scripts/hrr/baselines.py -data /home/user/data/hrr/s3 -out /home/user/data/results/learn/baselines/base

Trains on the first 75 % of the recording by time; the trees stop early on the
rest. Noise is weighted so that both labels count alike, as for the CNN.
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402


class Inputs:
    """Features and side inputs as one matrix; for the logistic regression NaN is
    filled with the training median, with a column that says it was missing, and
    all is scaled."""

    def fit(self, X):
        self.med = np.nanmedian(X, 0)
        self.med = np.where(np.isfinite(self.med), self.med, 0)
        self.miss = np.where(np.isnan(X).any(0))[0]
        Z = self._fill(X)
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-6
        return self

    def _fill(self, X):
        Z = np.where(np.isnan(X), self.med, X)
        return np.concatenate([Z, np.isnan(X[:, self.miss]).astype(np.float32)], 1)

    def linear(self, X):
        return (self._fill(X) - self.mu) / self.sd


def matrix(d):
    return np.concatenate([d.feats, d.side], 1).astype(np.float64)


def balanced(y):
    y = np.asarray(y).astype(bool)
    return np.where(y, 0.5 / max(y.mean(), 1e-9), 0.5 / max(1 - y.mean(), 1e-9))


def fit(folder, out, seed=1, threads=2):
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    t0 = time.time()
    d = data.Dump(folder)
    tr, va = d.time_split(0.75)
    groups = data.Groups(d.meta, tr)
    cls = groups.labels(d.meta)
    X = matrix(d)
    y = d.noise
    inp = Inputs().fit(X[tr])
    res = dict(groups=groups.names, data=os.path.abspath(folder), seconds={})
    models = dict(inputs=inp, groups=groups.names)

    t = time.time()
    lr = LogisticRegression(max_iter=2000)
    lr.fit(inp.linear(X[tr]), y[tr], sample_weight=balanced(y[tr]))
    models["lr_noise"] = lr
    res["seconds"]["lr_noise"] = time.time() - t

    t = time.time()
    # Early stopping on the last part by time: HistGradientBoosting takes its own
    # random validation share, so the split is done here by hand.
    gb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.1, max_leaf_nodes=31, early_stopping=False, random_state=seed)
    gb = best_iter(gb, X[tr], y[tr], X[va], y[va], balanced(y[tr]), balanced(y[va]))
    models["gbt_noise"] = gb
    res["seconds"]["gbt_noise"] = time.time() - t

    tt = tr[cls[tr] >= 0]
    vv = va[cls[va] >= 0]
    t = time.time()
    lrc = LogisticRegression(max_iter=2000)
    lrc.fit(inp.linear(X[tt]), cls[tt])
    models["lr_class"] = lrc
    res["seconds"]["lr_class"] = time.time() - t

    t = time.time()
    gbc = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.15, max_leaf_nodes=31, early_stopping=False, random_state=seed)
    gbc = best_iter(gbc, X[tt], cls[tt], X[vv], cls[vv])
    models["gbt_class"] = gbc
    res["seconds"]["gbt_class"] = time.time() - t
    res["gbt_noise_iter"], res["gbt_class_iter"] = gb.best, gbc.best
    os.makedirs(out, exist_ok=True)
    pickle.dump(models, open(os.path.join(out, "models.pkl"), "wb"))
    res["total_seconds"] = time.time() - t0
    json.dump(res, open(os.path.join(out, "info.json"), "w"), indent=1)
    print(json.dumps(res), flush=True)
    return models


class Staged:
    """Boosted trees read at the iteration that did best on the validation part
    (fitted once; later iterations are ignored)."""

    def __init__(self, gb, best):
        self.gb, self.best = gb, best
        self.classes_ = gb.classes_

    def predict_proba(self, X):
        for i, p in enumerate(self.gb.staged_predict_proba(X)):
            if i + 1 == self.best:
                return p
        return p


def best_iter(gb, X, y, Xv, yv, w=None, wv=None):
    """Fits once with max_iter and keeps the iteration with the least validation loss."""
    from sklearn.metrics import log_loss
    gb.fit(X, y, sample_weight=w)
    labels = gb.classes_
    losses = [log_loss(yv, p, sample_weight=wv, labels=labels) for p in gb.staged_predict_proba(Xv)]
    return Staged(gb, int(np.argmin(losses)) + 1)


def load(out):
    return pickle.load(open(os.path.join(out, "models.pkl"), "rb"))


def predict(models, d, rows=None, class_rows=None):
    """Noise probability (at even odds) on rows, and class probabilities on
    class_rows (none if None), of each model."""
    X = matrix(d)
    rows = np.arange(len(X)) if rows is None else rows
    o = {}
    for k in ("lr", "gbt"):
        Xk = models["inputs"].linear(X[rows]) if k == "lr" else X[rows]
        o[k] = dict(noise=models[f"{k}_noise"].predict_proba(Xk)[:, 1])
        if class_rows is not None:
            m = models[f"{k}_class"]
            Xc = models["inputs"].linear(X[class_rows]) if k == "lr" else X[class_rows]
            # Classes a model never saw get probability 0.
            full = np.zeros((len(class_rows), len(models["groups"])))
            full[:, m.classes_] = m.predict_proba(Xc)
            o[k]["cls"] = full
    return o


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("-data", required=True)
    p.add_argument("-out", required=True)
    a = p.parse_args()
    fit(a.data, a.out)
