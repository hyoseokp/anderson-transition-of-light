"""Mobility edges: finite-size scaling of <ln g> in frequency windows with one critical conductance.

    python analysis/edges.py analysis/data/merged_rows.json --out analysis/edges.json [--boot 400] [--sizes 8 12 16 24] [--tex analysis/edges.tex]
        [--map analysis/phase.json] [--linear] [--low -4 --high 0.6]

Windows of two neighbouring frequency bins on either side of the vacancy level, six per side. In window w

    <ln g> = ln g_c + u + a2 u^2 + a3 u^3,   u = b_w ln(c / c_w) [L / (16a)]^(1/nu),

with the edge c_w and the slope b_w of each window and common ln g_c, a2, a3 and nu, fitted to all means between --low and
--high. Then a power law for the distance of the edges from the level, D = |a/lambda - 0.5030| / 0.5030 in percent:
c_w = A D^p, the same for both sides. Intervals are 16-84% of fits to resampled structures: one set of sample indices per
size for the nested concentrations, an independent set for each of the others (as in phase.py). Also stored: chi^2 of the
power law with the covariance of the edges, the mean ratio of the edges above and below the level, the fit with
a separate ln g_c in every window, and the count of windows in which <ln g> changes from 16a to 24a in the direction
expected from the edges of a fit to 8a, 12a and 16a alone. --map counts the cells of the map of Fig. 3(c) with a slope of
more than twice its error on the side of the lines that the sign asks for. --linear takes u = b_w (c - c_w) [L / (16a)]^(1/nu).
"""
import argparse, json
import numpy as np
from scipy.optimize import least_squares

LEVEL = 0.5030
NESTED = (0.75, 0.9, 1, 1.25, 1.5, 1.75, 2, 2.5)  # as in fits.py
FLOOR = 1e-8  # single-precision floor of T

p = argparse.ArgumentParser()
p.add_argument("rows")
p.add_argument("--out", required=True)
p.add_argument("--boot", type=int, default=400)
p.add_argument("--sizes", type=int, nargs="+", default=[8, 12, 16, 24])
p.add_argument("--low", type=float, default=-4.)
p.add_argument("--high", type=float, default=.6)
p.add_argument("--seed", type=int, default=20261222)
p.add_argument("--tex")
p.add_argument("--map")
p.add_argument("--linear", action="store_true")
o = p.parse_args()
rows = json.load(open(o.rows, encoding="utf-8"))["rows"]
cs = sorted({int(r["case"][1:]) / 100 for r in rows})
x = np.asarray(rows[0]["x"], float)
k0 = int(np.argmin(abs(x * .5 - LEVEL)))
WINDOWS = [(side, k) for side in (-1, 1) for k in range(1, 12, 2)]
D = np.array([(k + .5) * .0005 / LEVEL * 100 for _, k in WINDOWS])
DATA = {}  # (c, L) -> sample indices, ln g per sample and window; None where the 8a cube is near the floor
for c in cs:
    for L in (8, 12, 16, 24):
        rs = sorted((r for r in rows if r["case"] == f"C{round(c * 100):03d}" and round(2 * r["L"]) == L), key=lambda r: r["index"])
        if rs:
            T = np.asarray([r["T"] for r in rs], float)
            g = np.log(np.clip(T, FLOOR / 10, None)) + np.log(2 * np.pi * (L / 2 * x) ** 2)
            DATA[c, L] = (np.asarray([r["index"] for r in rs]), np.stack([g[:, [k0 + s * k, k0 + s * (k + 1)]].mean(1) for s, k in WINDOWS], 1),
                          np.array([np.median(T[:, [k0 + s * k, k0 + s * (k + 1)]]) for s, k in WINDOWS]))
CELLS = [(w, c, L) for w in range(len(WINDOWS)) for c in cs for L in (8, 12, 16, 24) if (c, L) in DATA and DATA[c, 8][2][w] > 100 * FLOOR]


def table(sizes, pick=None):
    """Rows (window, c, L, mean, standard error); the errors are those of the full set."""
    out = []
    for w, c, L in CELLS:
        if L in sizes:
            v = DATA[c, L][1][:, w]
            out.append((w, c, L, (v if pick is None else v[pick[c, L]]).mean(), max(v.std(ddof=1) / np.sqrt(len(v)), .05)))
    return np.array(out)


def split(q, common):
    n, m = len(WINDOWS), 1 if common else len(WINDOWS)
    return q[:m], q[m:m + n], np.exp(q[m + n:m + 2 * n]), q[m + 2 * n:]


def fit(t, common=True, start=None):
    """Least squares with the analytic derivative. Returns (parameters, chi^2, degrees of freedom)."""
    n, m, w, i = len(WINDOWS), 1 if common else len(WINDOWS), t[:, 0].astype(int), np.arange(len(t))
    lc, ll = np.log(t[:, 1]), np.log(t[:, 2] / 16)

    def parts(q):
        g, c, b, (a2, a3, inu) = split(q, common)
        s = np.exp(inu * ll)
        return g, c, b, a2, a3, s, b[w] * (t[:, 1] - c[w] if o.linear else lc - np.log(c[w])) * s

    def res(q):
        g, c, b, a2, a3, s, u = parts(q)
        return ((g[0] if common else g[w]) + u + a2 * u ** 2 + a3 * u ** 3 - t[:, 3]) / t[:, 4]

    def jac(q):
        g, c, b, a2, a3, s, u = parts(q)
        d, J = 1 + 2 * a2 * u + 3 * a3 * u ** 2, np.zeros((len(t), len(q)))
        J[i, 0 if common else w] = 1
        J[i, m + w], J[i, m + n + w] = -d * b[w] / (1 if o.linear else c[w]) * s, d * u
        J[:, m + 2 * n], J[:, m + 2 * n + 1], J[:, m + 2 * n + 2] = u ** 2, u ** 3, d * u * ll
        return J / t[:, 4:5]

    q = np.concatenate([[-1.8] * m, 2.1 * D ** .47, [np.log(4.)] * n, [0, 0, .8]]) if start is None else start
    lo = np.concatenate([[-5] * m, [.4] * n, [np.log(.3)] * n, [-.5, -.3, .2]])
    hi = np.concatenate([[1] * m, [4] * n, [np.log(40)] * n, [.5, .3, 2.5]])
    r = least_squares(res, np.clip(q, lo + 1e-6, hi - 1e-6), jac=jac, bounds=(lo, hi))
    return r.x, 2 * r.cost, len(t) - len(q)


def study(sizes, boot, rng):
    t = table(sizes)
    use = (t[:, 3] > o.low) & (t[:, 3] < o.high)
    best, free = fit(t[use]), fit(t[use], False)
    draws = []
    for _ in range(boot):
        pick = {}
        for L in sizes:
            n = max(len(DATA[c, L][0]) for c in cs if (c, L) in DATA)
            shared = rng.integers(0, n, n)
            for c in cs:
                if (c, L) in DATA:
                    where = {int(v): j for j, v in enumerate(DATA[c, L][0])}
                    pick[c, L] = np.array([where[int(v)] for v in (shared if c in NESTED else rng.integers(0, n, n)) if int(v) in where])
        draws.append(fit(table(sizes, pick)[use], True, best[0])[0])
    return t, use, best, free, np.array(draws)


def power(c, s):
    """(A, p) of c = A D^p."""
    f = lambda q: (np.log(c) - q[0] - q[1] * np.log(D)) / s
    q = least_squares(f, [np.log(2.1), .5]).x
    return np.exp(q[0]), q[1], float((f(q) ** 2).sum())


rng = np.random.default_rng(o.seed)
sizes = tuple(o.sizes)
t, use, best, free, draws = study(sizes, o.boot, rng)
g, c, b, (a2, a3, inu) = split(best[0], True)
C = draws[:, 1:1 + len(WINDOWS)]
s = np.log(C).std(0)
A, e, chi = power(c, s)
P = np.array([power(v, s)[:2] for v in C])
band = lambda v: np.percentile(v, [16, 84], axis=0).tolist()
dev = np.log(c) - np.log(A) - e * np.log(D)
ratio = lambda v: np.exp((np.log(v[..., 6:]) - np.log(v[..., :6])).mean(-1))
# the largest cubes against the edges of the three smaller ones
c3 = fit(*(lambda q: (q[(q[:, 3] > o.low) & (q[:, 3] < o.high)],))(table((8, 12, 16))))[0]
A3, e3, _ = power(split(c3, True)[1], s)
hits = []
for w, cc, L in CELLS:
    if L == 24:
        hits.append((float(np.log(cc / (A3 * D[w] ** e3))), float(DATA[cc, 24][1][:, w].mean() - DATA[cc, 16][1][:, w].mean())))
hits = np.array(hits)
far = abs(hits[:, 0]) > .05
right = np.sign(hits[:, 0]) == np.sign(hits[:, 1])
line = np.geomspace(.05, 1.6, 60)
cf = split(free[0], False)[1]  # edges with a separate ln g_c
out = dict(level=LEVEL, sizes=list(sizes), boot=o.boot, cut=[o.low, o.high], points=int(use.sum()), chi2=best[1], dof=best[2],
           ln_gc=float(g[0]), ln_gc_band=band(draws[:, 0]), nu=float(1 / inu), nu_band=band(1 / draws[:, -1]),
           edges=[dict(side=side, d=side * (k + .5) * .0005, D=float(D[n]), c=float(c[n]), lo=float(np.percentile(C[:, n], 16)), hi=float(np.percentile(C[:, n], 84)))
                  for n, (side, k) in enumerate(WINDOWS)],
           free=dict(chi2=free[1], dof=free[2], ln_gc=free[0][:len(WINDOWS)].tolist(), c=cf.tolist(), inverse=float(1 / power(cf, 1.)[1])),
           power=dict(A=float(A), p=float(e), A_band=band(P[:, 0]), p_band=band(P[:, 1]), inverse_band=band(1 / P[:, 1]), chi2=chi, chi2_cov=float(dev @ np.linalg.solve(np.cov(np.log(C).T), dev)), largest=float(abs(np.exp(dev) - 1).max())),
           ratio=float(ratio(c)), ratio_band=band(ratio(C)),
           line=dict(D=line.tolist(), c=(A * line ** e).tolist(), lo=np.percentile(P[:, :1] * line ** P[:, 1:], 16, 0).tolist(), hi=np.percentile(P[:, :1] * line ** P[:, 1:], 84, 0).tolist()),
           check24=dict(A=float(A3), p=float(e3), below=[int((right & far & (hits[:, 0] < 0)).sum()), int((far & (hits[:, 0] < 0)).sum())],
                        above=[int((right & far & (hits[:, 0] > 0)).sum()), int((far & (hits[:, 0] > 0)).sum())]))
if o.map:  # cells of the map with a slope of more than twice its error, and the side of the lines on which they lie
    m = json.load(open(o.map, encoding="utf-8")); d, y = np.asarray(m["d"]), np.asarray(m["c"]); z = np.asarray(m["slope"], float) / np.asarray(m["err"], float)
    at = lambda v: A * (np.maximum(abs(v), 1e-9) / LEVEL * 100) ** e
    h = (d[1] - d[0]) / 2; yb = np.concatenate([[1.5 * y[0] - .5 * y[1]], (y[1:] + y[:-1]) / 2, [1.5 * y[-1] - .5 * y[-2]]])
    seen = ~np.asarray(m["mask"], bool) & np.isfinite(z) & (abs(np.nan_to_num(z)) > 2); agree = (z > 0) == (y[:, None] > at(d))
    crossed = (at(np.maximum(abs(d) - h, 0)) < yb[1:, None]) & (at(abs(d) + h) > yb[:-1, None])
    out["map"] = dict(cells=int(seen.sum()), agree=int((seen & agree).sum()), other_crossed=int((seen & ~agree & crossed).sum()))
json.dump(out, open(o.out, "w", encoding="utf-8"))
print(f"{out['points']} means, chi2 {best[1]:.1f}/{best[2]}, ln g_c {g[0]:.2f} ({out['ln_gc_band'][0]:.2f} to {out['ln_gc_band'][1]:.2f}), nu {1 / inu:.2f} ({out['nu_band'][0]:.2f} to {out['nu_band'][1]:.2f})")
print(f"a separate ln g_c per window: chi2 {free[1]:.1f}/{free[2]}, edges change by {100 * (cf / c - 1).min():+.1f} to {100 * (cf / c - 1).max():+.1f}%, D ~ c^{out['free']['inverse']:.2f}")
for q in out["edges"]:
    print(f"  {q['side'] * q['D']:+.3f}% | c {q['c']:.2f} ({q['lo']:.2f}-{q['hi']:.2f})")
print(f"c = {A:.2f} D^{e:.3f} ({out['power']['p_band'][0]:.3f}-{out['power']['p_band'][1]:.3f}), D ~ c^{1 / e:.2f} ({out['power']['inverse_band'][0]:.2f}-{out['power']['inverse_band'][1]:.2f}), chi2 {chi:.1f}/10")
print(f"chi2 of the power law with the covariance {out['power']['chi2_cov']:.0f}/10, largest deviation {out['power']['largest']:.3f}; edges above / below the level {out['ratio']:.3f} ({out['ratio_band'][0]:.3f}-{out['ratio_band'][1]:.3f})")
if o.tex:
    q = out["edges"]
    with open(o.tex, "w") as f:
        for n in range(6):
            f.write(f"${(2 * n + 1) * .0005:.4f}$, ${(2 * n + 2) * .0005:.4f}$ & " + " & ".join(f"${v['c']:.2f}$ (${v['lo']:.2f}$ to ${v['hi']:.2f}$)" for v in (q[n], q[n + 6])) + "\\\\\n")
print("24a against the edges of 8a-16a:", out["check24"])
if o.map:
    print(f"map: {out['map']['cells']} cells with a slope of more than twice its error, {out['map']['agree']} on the side of the lines that the sign asks for, {out['map']['other_crossed']} of the others crossed by a line")
