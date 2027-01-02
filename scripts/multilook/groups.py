"""Groups of radar looks that are taken to be one entity, and pairs of groups
to join or keep apart, from the arrays of `fusion looks`.

Every extractor, in Go or in Python, reads the same groups, so that their results
compare. Only looks that a track took and whose track has a course are used: the
aspect comes from that course, as in the fusion.

  kind 0 "truth":  one true entity, 30 minutes (the best that grouping can be)
  kind 1 "pass":   one track, one pass of one satellite
  kind 2 "window": one track, 30 minutes, all satellites

Pairs are of window groups of different tracks: the second begins after the
first ends, at most two hours later, and near enough to be the same thing.
p_same says whether their main entities are the same.

  python3 scripts/multilook/groups.py looks.npz groups.npz
"""
import sys

import numpy as np

WINDOW = 1800.0
MAX_GAP = 7200.0
NEGATIVES = 12  # at most, for each group


def main(src, dst, seed=1):
    z = np.load(src, allow_pickle=False)
    n = len(z["t"])
    t, track, entity, passid = z["t"], z["track"], z["entity"], z["pass"]
    aspect, sigma = z["est_aspect_deg"], z["track_course_sigma_deg"]
    usable = (track >= 0) & np.isfinite(aspect)
    rows_of, kinds, ents, purity, t0, t1, lon, lat, keys = [], [], [], [], [], [], [], [], []

    def add(rows, kind, key):
        rows = np.sort(rows)
        rows = rows[np.argsort(t[rows], kind="stable")]
        e = entity[rows]
        real = e[e >= 0]
        if len(real):
            vals, counts = np.unique(real, return_counts=True)
            main = vals[np.argmax(counts)]
            p = counts.max() / len(rows)
        else:
            main, p = -1, 1.0
        rows_of.append(rows)
        kinds.append(kind)
        ents.append(main)
        purity.append(p)
        t0.append(t[rows].min())
        t1.append(t[rows].max())
        lon.append(np.median(z["lon"][rows]))
        lat.append(np.median(z["lat"][rows]))
        keys.append(key)

    def windows(rows, kind, key):
        rows = rows[np.argsort(t[rows], kind="stable")]
        start = 0
        for i in range(1, len(rows) + 1):
            if i == len(rows) or t[rows[i]] - t[rows[start]] > WINDOW:
                add(rows[start:i], kind, key)
                start = i

    u = np.flatnonzero(usable)
    # kind 0: by true entity (false alarms have none and are left out)
    for e in np.unique(entity[u]):
        if e < 0:
            continue
        windows(u[entity[u] == e], 0, int(e))
    # kind 1 and 2: by track
    order = u[np.argsort(track[u], kind="stable")]
    cuts = np.flatnonzero(np.diff(track[order])) + 1
    for rows in np.split(order, cuts):
        tr = int(track[rows[0]])
        for p in np.unique(passid[rows]):
            add(rows[passid[rows] == p], 1, tr)
        windows(rows, 2, tr)

    kinds = np.array(kinds, np.int8)
    ents = np.array(ents, np.int32)
    t0, t1 = np.array(t0), np.array(t1)
    lon, lat = np.array(lon), np.array(lat)
    keys = np.array(keys, np.int32)
    start = np.zeros(len(rows_of) + 1, np.int64)
    start[1:] = np.cumsum([len(r) for r in rows_of])
    rows = np.concatenate(rows_of).astype(np.int64)

    # Pairs of window groups of different tracks.
    rng = np.random.default_rng(seed)
    w = np.flatnonzero(kinds == 2)
    speed = {0: 40.0, 1: 15.0, 2: 300.0}
    mode = z["mode"]
    dom = np.array([np.bincount(mode[rows[start[g]:start[g + 1]]], minlength=3).argmax() for g in range(len(kinds))], np.int8)
    pa, pb, same = [], [], []
    by_t = w[np.argsort(t0[w])]
    t0s = t0[by_t]
    for a in w:
        lo = np.searchsorted(t0s, t1[a])
        hi = np.searchsorted(t0s, t1[a] + MAX_GAP)
        cand = by_t[lo:hi]
        cand = cand[(keys[cand] != keys[a]) & (dom[cand] == dom[a])]
        if len(cand) == 0:
            continue
        gap = t0[cand] - t1[a]
        dx = (lon[cand] - lon[a]) * 111e3 * np.cos(np.radians(lat[a]))
        dy = (lat[cand] - lat[a]) * 111e3
        near = np.hypot(dx, dy) < speed[int(dom[a])] * gap + 20e3
        cand = cand[near]
        if len(cand) == 0 or ents[a] < 0:
            continue
        pos = cand[ents[cand] == ents[a]]
        neg = cand[(ents[cand] != ents[a]) & (ents[cand] >= 0)]
        if len(neg) > NEGATIVES:
            neg = rng.choice(neg, NEGATIVES, replace=False)
        for b in pos:
            pa.append(a); pb.append(b); same.append(True)
        for b in neg:
            pa.append(a); pb.append(b); same.append(False)

    np.savez(dst, g_start=start, g_rows=rows, g_kind=kinds, g_entity=ents, g_purity=np.array(purity, np.float32),
             g_t0=t0, g_t1=t1, g_lon=lon, g_lat=lat, g_key=keys, g_domain=dom,
             p_a=np.array(pa, np.int32), p_b=np.array(pb, np.int32), p_same=np.array(same, bool))
    sizes = np.diff(start)
    for k, name in enumerate(["truth", "pass", "window"]):
        s = sizes[kinds == k]
        print(f"{name}: {len(s)} groups, looks median {np.median(s):.0f}, mean {s.mean():.1f}, purity {np.mean(np.array(purity)[kinds == k]):.3f}")
    print(f"pairs: {len(pa)}, same {int(np.sum(same))}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
