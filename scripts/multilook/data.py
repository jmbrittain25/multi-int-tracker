"""Training arrays for the learned multi-look extractors: one chip and one row of
numbers for each radar look, from the arrays of `fusion looks`.

The chip is the power above noise along the line of sight, in metres from the
target's centroid, at three fixed scales of 64 cells each:

  fine    0.375 m a cell,  24 m in all (cars, parts of trucks)
  middle  1.5 m a cell,    96 m        (aircraft, small boats)
  coarse  6 m a cell,     384 m        (ships up to 290 m, at any aspect)

Fixed scales keep metres as metres, so the net reads length straight off the
chip, and a car and a ship are each seen at a scale that suits them. A chip
scaled by the measured extent would lose that, and the extent would then have
to be trusted as a number. Each scale has two channels: log10 of the mean power
over noise in the cell (0 for noise), and the power above noise as a share of
the strongest cell of that scale.

Only the bins around what the look measured count: those from the first to the
last bin more than 4.6 times the noise, within 200 m of the measured range,
widened by two resolutions and a tenth of that extent. Outside, the chip holds
the noise. The simulator sizes its chips by the true extent of the target, so
reading the edge of the chip would learn the truth; this cut stops that.

The numbers of a look (SCALARS) are plain physics, not normalised: the nets
normalise them with the means of the training data, which they keep. The Go
port is internal/hrr/setnet/chip.go; the two must give the same chip.

  python3 scripts/multilook/data.py /home/user/work/dev3.npz /home/user/work/learned/dev3-looks.npz
"""
import math
import sys

import numpy as np

SCALES = (0.375, 1.5, 6.0)
CELLS = 64
CHANNELS = 2 * len(SCALES)
THRESHOLD = 4.6  # times the mean noise in one bin
REACH = 200.0  # metres from the measured range
MIN_RATIO = 0.1  # floor of the power over noise, before the log

SCALARS = ["sin_aspect", "cos_aspect", "aspect_sigma", "grazing", "log2_bandwidth", "rcs", "snr", "noise_db",
           "log_range_rate", "ground", "maritime", "air", "log_extent"]
NSCALAR = len(SCALARS)


def chip(power, noise, ref, bin_m, res_m):
    """The chip of one look: power in m² per bin (float64), the mean noise of a
    bin in m², the bin at the measured range, metres between bins and the
    resolution. Returns the chip (CHANNELS x CELLS, float32) and the measured
    extent in metres (0 if nothing stood out)."""
    n = len(power)
    r = power / noise
    pos = (np.arange(n, dtype=np.float64) - ref) * bin_m
    strong = np.flatnonzero((r > THRESHOLD) & (np.abs(pos) <= REACH))
    if len(strong):
        lo, hi = pos[strong[0]], pos[strong[-1]]
        w = r[strong] - 1.0
        c = float(np.dot(pos[strong], w) / np.sum(w))
        extent = hi - lo + bin_m
    else:
        lo = hi = c = 0.0
        extent = 0.0
    margin = 2 * res_m + 0.1 * (hi - lo)
    keep = (pos >= lo - margin) & (pos <= hi + margin)
    g = np.where(keep, r - 1.0, 0.0)
    edges = (np.arange(n + 1, dtype=np.float64) - 0.5 - ref) * bin_m
    F = np.zeros(n + 1)
    F[1:] = np.cumsum(g * bin_m)
    out = np.zeros((CHANNELS, CELLS), np.float32)
    k = np.arange(CELLS + 1, dtype=np.float64) - CELLS // 2
    for s, w in enumerate(SCALES):
        q = c + k * w
        mean = 1.0 + np.diff(np.interp(q, edges, F)) / w
        out[2 * s] = np.log10(np.maximum(mean, MIN_RATIO))
        ex = np.maximum(mean - 1.0, 0.0)
        top = ex.max()
        if top > 0:
            out[2 * s + 1] = ex / top
    return out, extent


def folded(a):
    a = np.mod(a + 360.0, 360.0)
    return np.where(a > 180, 360 - a, a)


def scalars(aspect, sigma, grazing, bandwidth, rcs, snr, noise_db, rate, mode, extent):
    """The numbers of looks, as arrays; aspect and sigma in degrees (NaN aspect: unknown)."""
    f = np.radians(folded(np.nan_to_num(aspect, nan=90.0)))
    sig = np.where(np.isfinite(aspect), np.nan_to_num(sigma, nan=180.0), 180.0)
    o = np.zeros((len(f), NSCALAR), np.float32)
    o[:, 0] = np.sin(f)
    o[:, 1] = np.cos(f)
    o[:, 2] = np.minimum(sig, 180.0) / 90.0
    o[:, 3] = grazing / 45.0
    o[:, 4] = np.log2(bandwidth / 150e6)
    o[:, 5] = rcs / 20.0
    o[:, 6] = snr / 20.0
    o[:, 7] = noise_db / 10.0
    o[:, 8] = np.log1p(np.abs(rate)) / 3.0
    for m in range(3):
        o[:, 9 + m] = mode == m
    o[:, 12] = np.log1p(extent) / 3.0
    return o


def build(src, dst=None):
    z = np.load(src)
    n = len(z["t"])
    ps, prof = z["prof_start"], z["profile"]
    noise_db, ref, bin_m, res = z["noise_dbsm"], z["ref_bin"], z["bin_m"], z["resolution_m"]
    chips = np.zeros((n, CHANNELS, CELLS), np.float32)
    extent = np.zeros(n, np.float32)
    for i in range(n):
        p = 10.0 ** (prof[ps[i]:ps[i + 1]].astype(np.float64) / 10.0)
        chips[i], extent[i] = chip(p, 10.0 ** (float(noise_db[i]) / 10.0), float(ref[i]), float(bin_m[i]), float(res[i]))
    aspect = z["est_aspect_deg"].astype(np.float64)
    sigma = z["track_course_sigma_deg"].astype(np.float64)
    sc = scalars(aspect, sigma, z["grazing_deg"].astype(np.float64), z["bandwidth_hz"].astype(np.float64),
                 z["rcs_dbsm"].astype(np.float64), z["snr_db"].astype(np.float64), noise_db.astype(np.float64),
                 z["range_rate_mps"].astype(np.float64), z["mode"], extent.astype(np.float64))
    usable = (z["track"] >= 0) & np.isfinite(aspect)
    tc = z["true_class"].astype(np.int64)
    out = dict(chips=chips, scalars=sc, extent=extent, usable=usable, noise=z["noise"], cls=tc,
               log_length=np.log(z["true_length_m"]).astype(np.float32),
               log_width=np.log(z["true_width_m"]).astype(np.float32),
               entity=z["entity"], track=z["track"], mode=z["mode"], t=z["t"], aspect=aspect.astype(np.float32),
               sigma=sigma.astype(np.float32), true_aspect=z["true_aspect_deg"], class_domain=z["class_domain"],
               class_names=z["class_names"], entity_class=z["entity_class"])
    if dst:
        np.savez(dst, **out)
    return out


def fixture(src, dst, n=12, seed=4):
    """A few looks and their chips as JSON, for the Go test of the same chips
    (internal/hrr/setnet/chip_test.go): of several classes, and noise."""
    import json
    z = np.load(src)
    rng = np.random.default_rng(seed)
    usable = (z["track"] >= 0) & np.isfinite(z["est_aspect_deg"])
    tc = z["true_class"]
    rows = [int(rng.choice(np.flatnonzero(usable & (tc == c)))) for c in (0, 3, 7, 9, 11, 15, 16, 23)]
    rows += [int(r) for r in rng.choice(np.flatnonzero(z["noise"]), n - len(rows), replace=False)]
    ps, prof = z["prof_start"], z["profile"]
    out = []
    for i in rows:
        p = prof[ps[i]:ps[i + 1]]
        c, e = chip(10.0 ** (p.astype(np.float64) / 10.0), 10.0 ** (float(z["noise_dbsm"][i]) / 10.0), float(z["ref_bin"][i]),
                    float(z["bin_m"][i]), float(z["resolution_m"][i]))
        f = lambda k: float(z[k][i])
        sc = scalars(np.array([f("est_aspect_deg")]), np.array([f("track_course_sigma_deg")]), np.array([f("grazing_deg")]),
                     np.array([f("bandwidth_hz")]), np.array([f("rcs_dbsm")]), np.array([f("snr_db")]), np.array([f("noise_dbsm")]),
                     np.array([f("range_rate_mps")]), np.array([int(z["mode"][i])]), np.array([e]))[0]
        nan = lambda v: None if not np.isfinite(v) else v
        out.append({"row": i, "profile_db": [float(v) for v in p], "noise_db": f("noise_dbsm"), "ref_bin": f("ref_bin"),
                    "bin_m": f("bin_m"), "resolution_m": f("resolution_m"), "aspect": nan(f("est_aspect_deg")),
                    "aspect_sigma": nan(f("track_course_sigma_deg")), "grazing": f("grazing_deg"), "bandwidth": f("bandwidth_hz"),
                    "rcs": f("rcs_dbsm"), "snr": f("snr_db"), "range_rate": f("range_rate_mps"),
                    "mode": ["ground", "maritime", "air"][int(z["mode"][i])], "extent": e,
                    "chip": [float(v) for v in c.ravel()], "scalars": [float(v) for v in sc]})
    with open(dst, "w") as fh:
        json.dump(out, fh)


if __name__ == "__main__":
    if sys.argv[1] == "fixture":
        fixture(sys.argv[2], sys.argv[3])
    else:
        build(sys.argv[1], sys.argv[2])
