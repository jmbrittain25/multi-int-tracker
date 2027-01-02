"""Reads a dump of HRR chips (what `extract` writes) and splits it.

A dump is a folder with chips.npy [N, C], side.npy [N, S], feats.npy [N, F],
feats.json and meta.csv, one row per detection, in the same order in all.
"""
import json
import os

import numpy as np
import pandas as pd

# The classes of internal/class/class.go.
CLASS_IDS = ["car", "pickup", "box_truck", "tractor_trailer", "bus", "tracked_vehicle", "radar_vehicle",
             "container_ship", "bulk_carrier", "tanker", "ferry", "fishing_boat", "patrol_boat", "frigate", "fast_boat",
             "airliner", "widebody", "turboprop", "business_jet", "light_aircraft", "helicopter", "fighter", "transport", "drone",
             "amphibious_vehicle", "seaplane"]

# Without fixed classes: classes with fewer looks or entities than these in the training part are
# folded into a group of their domain and size (see Groups).
LEAST_LOOKS, LEAST_ENTITIES = 150, 4


class Dump:
    def __init__(self, folder):
        self.folder = folder
        self.chips = np.load(os.path.join(folder, "chips.npy")).astype(np.float32)
        self.side = np.load(os.path.join(folder, "side.npy")).astype(np.float32)
        self.feats = np.load(os.path.join(folder, "feats.npy")).astype(np.float32)
        fj = os.path.join(folder, "feats.json")
        self.feat_info = json.load(open(fj)) if os.path.exists(fj) else {}
        m = pd.read_csv(os.path.join(folder, "meta.csv"), keep_default_na=False, na_values=[""], low_memory=False)
        for c in ("collected", "available"):
            if c in m and pd.api.types.is_numeric_dtype(m[c]):
                m[c] = pd.to_datetime(m[c], unit="s", utc=True)
            elif c in m:
                m[c] = pd.to_datetime(m[c], utc=True, format="ISO8601")
        for c in ("entity", "class", "noise_kind", "domain", "sensor", "mode"):
            if c in m:
                m[c] = m[c].fillna("").astype(str)
        m["label_noise"] = m["label_noise"].astype(int)
        # The kind of noise is the first word of the truth note ("land_clutter
        # spot:L4521.3" is land_clutter); true detections have none, even with a note.
        m["noise_kind"] = [(k.split(" ")[0] or "unnamed") if nz else "" for k, nz in zip(m["noise_kind"], m["label_noise"])]
        self.meta = m
        n = len(m)
        assert len(self.chips) == n == len(self.side) == len(self.feats), (len(self.chips), n, len(self.side), len(self.feats))
        # Rows that a model cannot read at all are kept but marked.
        self.finite = np.isfinite(self.chips).all(1) & np.isfinite(self.side).all(1)

    @property
    def noise(self):
        return self.meta["label_noise"].to_numpy().astype(bool)

    def __len__(self):
        return len(self.meta)

    def time_split(self, share=0.75):
        """Indices of the first share of the recording by time of collection, and of the rest."""
        t = self.meta["collected"].astype("int64").to_numpy()
        cut = np.quantile(t, share)
        idx = np.arange(len(t))
        return idx[t <= cut], idx[t > cut]

    def side_names(self):
        return self.feat_info.get("side", [f"side{i}" for i in range(self.side.shape[1])])

    def feat_names(self):
        return self.feat_info.get("names", self.feat_info.get("feats", [f"f{i}" for i in range(self.feats.shape[1])]))


def fold_aspect(a):
    """Aspect folded to [0, 90]: 0 end on, 90 broadside. NaN stays NaN."""
    a = np.mod(np.asarray(a, float), 180.0)
    return np.minimum(a, 180.0 - a)


def size_name(length):
    if not np.isfinite(length):
        return "unknown"
    if length < 12:
        return "small"
    if length < 60:
        return "medium"
    return "large"


class Groups:
    """The coarse classes that a model learns: a class keeps its own name when the
    training part has enough looks and entities of it, else it joins the group of
    its domain and size, such as sea-small, and a group still too small joins one
    for its domain, such as sea-other."""

    def __init__(self, meta, train_idx, least_looks=LEAST_LOOKS, least_entities=LEAST_ENTITIES, fixed=True):
        m = meta.iloc[train_idx]
        m = m[m["label_noise"] == 0]
        looks = m.groupby("class").size()
        ents = m.groupby("class")["entity"].nunique()
        self.keep = sorted(c for c in looks.index if looks[c] >= least_looks and ents[c] >= least_entities)
        if fixed:
            # The classes of internal/class, whatever the counts: every model then
            # says the same classes, in the same order, as the tracker's beliefs.
            self.keep = sorted(CLASS_IDS)
        self.small = set()
        counts = pd.Series(self.names_of(m)).value_counts()
        self.small = {g for g, n in counts.items() if n < least_looks and g not in self.keep}
        self.names = sorted(set(self.names_of(m)) | (set(CLASS_IDS) if fixed else set()))
        self.index = {g: i for i, g in enumerate(self.names)}

    def names_of(self, meta):
        out = []
        for c, dom, ln in zip(meta["class"], meta["domain"], meta["length"]):
            if c in self.keep:
                out.append(c)
                continue
            g = f"{dom or 'other'}-{size_name(ln)}"
            out.append(f"{dom or 'other'}-other" if g in self.small else g)
        return out

    def labels(self, meta):
        """Group index of each row; -1 for noise and for groups not seen in training."""
        names = self.names_of(meta)
        noise = meta["label_noise"].to_numpy().astype(bool)
        return np.array([-1 if nz else self.index.get(g, -1) for g, nz in zip(names, noise)], np.int64)

    def describe(self, meta):
        m = meta[meta["label_noise"] == 0]
        rows = {}
        for g, c in zip(self.names_of(m), m["class"]):
            rows.setdefault(g, set()).add(c)
        return {g: sorted(v) for g, v in sorted(rows.items())}


def entity_codes(meta):
    """An integer per entity (-1 for noise), stable within one dump."""
    e = meta["entity"].to_numpy()
    codes, uniq = pd.factorize(e)
    codes = codes.astype(np.int64)
    codes[(e == "") | meta["label_noise"].to_numpy().astype(bool)] = -1
    return codes


# What the tracker says about aspect, as four more side inputs of the aspect
# variant: |cos|, |sin| of its guess, its sigma over 90 degrees (at most 1) and
# whether it has a guess at all. Without a guess: 0, 0, 1, 0. Go computes the same
# in nn.AspectInputs.
ASPECT_NAMES = ["aspect_abs_cos", "aspect_abs_sin", "aspect_sigma_over_90", "aspect_known"]


def aspect_inputs(guess_deg, sigma_deg, known):
    guess_deg, sigma_deg, known = np.broadcast_arrays(np.asarray(guess_deg, float), np.asarray(sigma_deg, float), np.asarray(known, bool))
    a = np.deg2rad(np.nan_to_num(guess_deg))
    out = np.stack([np.abs(np.cos(a)), np.abs(np.sin(a)), np.minimum(np.nan_to_num(sigma_deg, nan=90.0), 90.0) / 90.0, np.ones_like(a)], 1)
    k = known & np.isfinite(guess_deg)
    out[~k] = [0.0, 0.0, 1.0, 0.0]
    return out.astype(np.float32)


def tracker_aspect(aspect_true, rng, unknown_share=0.25, least=2.0, most=45.0):
    """A guess of aspect as a tracker might have it: the truth plus an error of a
    sigma drawn between least and most degrees, or no guess at all. Noise, which
    has no true aspect, gets a guess at random."""
    n = len(aspect_true)
    sigma = np.exp(rng.uniform(np.log(least), np.log(most), n))
    truth = np.where(np.isfinite(aspect_true), aspect_true, rng.uniform(0, 180, n))
    guess = truth + rng.normal(0, 1, n) * sigma
    known = rng.random(n) >= unknown_share
    return aspect_inputs(guess, sigma, known)
