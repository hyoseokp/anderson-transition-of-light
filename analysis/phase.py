"""Size dependence of the conductance on the plane of frequency and vacancy concentration, and its boundary.

    python analysis/phase.py analysis/data/merged_rows.json --out analysis/phase.json [--boot 400]

For every concentration and every frequency bin within `--span` of the vacancy level: the slope of <ln g> against ln L
over the cubes of 8a, 12a and 16a, with its standard error. For windows of `--pair` neighbouring bins on either side of
the level, kept apart: the concentration at which the slope changes sign. The slope is first made monotonic in the
concentration (pool-adjacent-violators, weights 1 / error^2), then the zero is interpolated. Error bands come from
resampling the structures: one set of sample indices per size for all nested concentrations (their vacancies are subsets
of one another), an independent set for each of the others. Also stored: <ln g> against frequency for all four sizes at
the concentrations that have 24a data.
"""
import argparse, json
import numpy as np

LEVEL = 0.5030
NESTED = (0.75, 0.9, 1, 1.25, 1.5, 1.75, 2, 2.5)  # as in fits.py
FLOOR = 1e-8  # single-precision floor of T
MAP_SIZES = (4, 6, 8)  # micrometres: 8a, 12a, 16a

p = argparse.ArgumentParser()
p.add_argument("rows")
p.add_argument("--out", required=True)
p.add_argument("--boot", type=int, default=400)
p.add_argument("--span", type=float, default=.0085)
p.add_argument("--pair", type=int, default=2)
o = p.parse_args()
rows = json.load(open(o.rows, encoding="utf-8"))["rows"]
cs = sorted({int(r["case"][1:]) / 100 for r in rows})
x = np.asarray(rows[0]["x"], float)
d_all = x * .5 - LEVEL
k0 = int(np.argmin(abs(d_all)))
half = int(round(o.span / .0005))
sel = np.arange(k0 - half, k0 + half + 1)
d = d_all[sel]


def family(c, L):
    """(sample indices, ln g on the selected bins, T on them) of one concentration and size, or None."""
    rs = sorted((r for r in rows if r["case"] == f"C{round(c * 100):03d}" and r["L"] == L), key=lambda r: r["index"])
    if not rs:
        return None
    T = np.asarray([r["T"] for r in rs], float)[:, sel]
    return (np.asarray([r["index"] for r in rs]), np.log(np.clip(T, FLOOR / 10, None)) + np.log(2 * np.pi * (L * x[sel]) ** 2), T)


DATA = {(c, L): family(c, L) for c in cs for L in (4, 6, 8, 12)}
lx = np.log([2 * L for L in MAP_SIZES])


def slopes(pick):
    """Slope of the mean of ln g against ln L and its error, arrays (concentration, bin). pick(c, L) -> row numbers."""
    b, e = np.empty((len(cs), len(sel))), np.empty((len(cs), len(sel)))
    for i, c in enumerate(cs):
        g = [DATA[c, L][1][pick(c, L)] for L in MAP_SIZES]
        y = np.array([v.mean(0) for v in g])
        s = np.array([np.maximum(v.std(0, ddof=1) / np.sqrt(len(v)), .02) for v in g])
        w = 1 / s ** 2
        xb = (w * lx[:, None]).sum(0) / w.sum(0)
        den = (w * (lx[:, None] - xb) ** 2).sum(0)
        b[i], e[i] = (w * (lx[:, None] - xb) * y).sum(0) / den, 1 / np.sqrt(den)
    return b, e


def everything(c, L):
    return np.arange(len(DATA[c, L][0]))


def monotone(y, w):
    """Weighted least-squares non-decreasing fit (pool adjacent violators)."""
    blocks = [[v, u, 1] for v, u in zip(y, w)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            a, b = blocks[i], blocks.pop(i + 1)
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1], a[2] + b[2]]
            i = max(i - 1, 0)
        else:
            i += 1
    return np.concatenate([[v] * n for v, _, n in blocks])


def crossing(c, y, w):
    """Concentration at which the monotone fit of the slope passes zero; None when it does not inside the range."""
    m = monotone(y, w)
    if m[0] >= 0 or m[-1] <= 0:
        return None
    j = int(np.flatnonzero(m > 0)[0])  # the first positive value; the one before is <= 0
    return float(c[j - 1] + (c[j] - c[j - 1]) * (0 - m[j - 1]) / (m[j] - m[j - 1]))


def windows():
    """Groups of `pair` neighbouring bins on each side of the level, outwards, as positions in `sel`."""
    out = []
    for side in (-1, 1):
        k = 1
        while k + o.pair - 1 <= half:
            out.append((side, [half + side * (k + j) for j in range(o.pair)]))
            k += o.pair
    return out


def boundary(pick):
    """For every window: the crossing, from window means of ln g per sample."""
    res = []
    for side, cols in windows():
        b, e, ok = [], [], []
        for c in cs:
            g = [DATA[c, L][1][pick(c, L)][:, cols].mean(1) for L in MAP_SIZES]
            y = np.array([v.mean() for v in g])
            s = np.array([max(v.std(ddof=1) / np.sqrt(len(v)), .02) for v in g])
            w = 1 / s ** 2
            xb = (w * lx).sum() / w.sum()
            den = (w * (lx - xb) ** 2).sum()
            b.append((w * (lx - xb) * y).sum() / den)
            e.append(1 / np.sqrt(den))
            ok.append(np.median(DATA[c, MAP_SIZES[0]][2][:, cols]) > 100 * FLOOR)  # the smallest cube still transmits
        ok = np.array(ok)
        res.append(crossing(np.array(cs)[ok], np.array(b)[ok], 1 / np.array(e)[ok] ** 2) if ok.sum() >= 4 else None)
    return res


slope, err = slopes(everything)
mask = np.array([np.median(DATA[c, MAP_SIZES[0]][2], 0) < 100 * FLOOR for c in cs])
best = boundary(everything)
rng = np.random.default_rng(20261220)
draws = []
for _ in range(o.boot):
    table = {}
    for L in MAP_SIZES:
        shared = rng.integers(0, 20, 20)  # sample indices, the same for all nested concentrations of this size
        for c in cs:
            idx = DATA[c, L][0]
            want = shared if c in NESTED else rng.integers(0, 20, 20)
            where = {int(v): n for n, v in enumerate(idx)}
            table[c, L] = np.array([where[int(v)] for v in want if int(v) in where])
    draws.append(boundary(lambda c, L: table[c, L]))
bands = []
for n, ((side, cols), c0) in enumerate(zip(windows(), best)):
    v = np.array([q[n] for q in draws if q[n] is not None], float)
    lo, hi = (np.percentile(v, [16, 84]) if len(v) >= max(10, .5 * o.boot) else (None, None))
    bands.append(dict(side=side, d_lo=float(min(abs(d[cols]))), d_hi=float(max(abs(d[cols]))), d=float(d[cols].mean()), c=c0,
                      lo=None if lo is None else float(lo), hi=None if hi is None else float(hi),
                      found=len(v) / max(o.boot, 1)))
spectra = {}
for c in cs:
    if DATA[c, 12] is None:
        continue
    spectra[f"{c:g}"] = {}
    for L in (4, 6, 8, 12):
        idx, g, T = DATA[c, L]
        spectra[f"{c:g}"][str(2 * L)] = dict(mean=g.mean(0).tolist(), se=(g.std(0, ddof=1) / np.sqrt(len(g))).tolist(),
                                             low=(np.median(T, 0) < 10 * FLOOR).tolist(), n=len(g))
json.dump(dict(level=LEVEL, c=cs, d=d.tolist(), slope=slope.tolist(), err=err.tolist(), mask=mask.tolist(), pair=o.pair, boot=o.boot,
               boundary=bands, spectra=spectra), open(o.out, "w", encoding="utf-8"))
print("concentrations:", cs)
print("window (signed detuning) | crossing c in % (16-84%) | share of resamplings with a crossing")
for b in sorted(bands, key=lambda b: b["d"]):
    mid = "none" if b["c"] is None else f"{b['c']:.2f}"
    rng_ = "" if b["lo"] is None else f" ({b['lo']:.2f}-{b['hi']:.2f})"
    print(f"  {b['d']:+.5f} | {mid}{rng_} | {b['found']:.2f}")
