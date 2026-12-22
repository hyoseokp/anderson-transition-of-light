"""Finite-size scaling of the conductance at the centre of the impurity band.

    python analysis/scaling.py [--half 0.002] [--lo 0.497] [--hi 0.510] [--out points.json] [--boot 200] ITEM ...

ITEM is c=family[:group]=rows.json[:run]@sizes[+rows.json[:run]@sizes], with c in percent and sizes in micrometres
(a = 0.5 um). The run is needed where one file holds several runs with the same family (control_rows.json).
Fractions that share their random numbers carry the same group label (default: the family itself, i.e. independent).
For every vacancy fraction c and cube size L the script takes ln g = ln(N T), N = 2 pi (L / lambda)^2, of each sample,
averaged over the frequencies within `half` (in a / lambda) of the band centre of that fraction. The band centre is the
transmission-weighted mean frequency inside [lo, hi], averaged over the samples and sizes of the fraction, so it does not
depend on L. It then fits <ln g>(c, L) = sum_k b_k u^k with u = (c - c_c) (L / L0)^(1 / nu), L0 = 16 a.
Within a group the vacancies of a smaller fraction are a subset of those of a larger one for the same sample index, so
the errors of c_c and nu come from resampling the sample indices of each size jointly for all fractions of a group.
"""
import argparse, json, numpy as np
from scipy.optimize import minimize

A = .5
p = argparse.ArgumentParser()
p.add_argument("--half", type=float, default=.002)
p.add_argument("--lo", type=float, default=.497)
p.add_argument("--hi", type=float, default=.510)
p.add_argument("--out")
p.add_argument("--boot", type=int, default=200)
p.add_argument("--lmin", type=float, default=0, help="smallest size kept in the fit, in units of a")
p.add_argument("--window", choices=("fraction", "sample"), default="fraction")
p.add_argument("--skip", type=float, default=-1, help="leave out the frequencies within this distance of the centre")
p.add_argument("--at", type=float, help="use this frequency (a / lambda) as the centre of every window")
p.add_argument("items", nargs="+")
o = p.parse_args()

data, group = {}, {}
for item in o.items:
    c, fam, src = item.split("=", 2)
    fam, _, grp = fam.partition(":")
    group[float(c)] = grp or fam
    for part in src.split("+"):
        path, ss = part.rsplit("@", 1); path, _, run = path.partition(".json"); run = run[1:]
        rows = json.load(open(path + ".json", encoding="utf-8"))["rows"]
        for L in (float(v) for v in ss.split(",")):
            sel = sorted((r for r in rows if r["case"] == fam and r["L"] == L and (not run or r.get("run") == run)), key=lambda r: r["index"])
            assert len({r["index"] for r in sel}) == len(sel), f"{part}: more than one run with {fam}, name it as FILE:RUN"
            if sel:
                data[float(c), L / A] = (np.asarray(sel[0]["x"]) * A, np.asarray([r["T"] for r in sel]), [r["index"] for r in sel])


def centre(x, T):
    m = (x >= o.lo) & (x <= o.hi)
    return (T[:, m] * x[m]).sum(1) / T[:, m].sum(1)


frac = {}
for (c, L), (x, T, _) in data.items():
    frac.setdefault(c, []).extend(centre(x, T).tolist())
band = {c: float(np.mean(v)) for c, v in frac.items()}
lng = {}  # (c, L) -> ln g of each sample
for (c, L), (x, T, idx) in sorted(data.items()):
    lnN = np.log(2 * np.pi * (L * x) ** 2)
    cen = centre(x, T)
    mid = [o.at if o.at else band[c] if o.window == "fraction" else ci for ci in cen]
    wins = [(np.abs(x - m) <= o.half + 1e-9) & (np.abs(x - m) > o.skip + 1e-9) for m in mid]
    lng[c, L] = np.asarray([(np.log(np.clip(t[w], 1e-300, None)) + lnN[w]).mean() for t, w in zip(T, wins)])
sizes = sorted({L for _, L in lng})
print(f"window: {o.at or o.window} centre +- {o.half}" + (f", without +- {o.skip}" if o.skip >= 0 else "") + f"; band centre searched in [{o.lo}, {o.hi}]")
print("  c (%) | band centre | <ln g> (se, n) at " + ", ".join(f"{L:.0f}a" for L in sizes) + " | slope d<ln g>/d ln L")
for c in sorted(band):
    cells, xs, ys, es = [], [], [], []
    for L in sizes:
        if (c, L) in lng:
            y = lng[c, L]
            cells.append(f"{y.mean():+.2f} ({y.std(ddof=1) / np.sqrt(len(y)):.2f}, n{len(y)})")
            xs.append(np.log(L)); ys.append(y.mean()); es.append(y.std(ddof=1) / np.sqrt(len(y)))
        else:
            cells.append("        -        ")
    s = ""
    if len(xs) > 1:
        w = 1 / np.asarray(es) ** 2
        co, cov = np.polyfit(xs, ys, 1, w=np.sqrt(w), cov="unscaled")
        s = f"{co[0]:+.2f} +- {np.sqrt(cov[0, 0]):.2f}"
    print(f"  {c:5.2f} | {band[c]:.4f} | " + "  ".join(cells) + " | " + s)

keys = [k for k in sorted(lng) if k[1] >= o.lmin]
C = np.asarray([k[0] for k in keys]); Ls = np.asarray([k[1] for k in keys])
nus = np.geomspace(.5, 4, 60)
ccs = np.linspace(min(C) - .25, max(C) + .25, 121)


def fit(y, e, order):
    best = (1e99,)
    for nu in nus:
        s = (Ls / 16) ** (1 / nu)
        for cc in ccs:
            u = (C - cc) * s
            M = np.stack([u ** k for k in range(order + 1)], 1) / e[:, None]
            b, *_ = np.linalg.lstsq(M, y / e, rcond=None)
            chi = ((M @ b - y / e) ** 2).sum()
            if chi < best[0]:
                best = (chi, nu, cc, b)

    def chi2(p):  # polish the grid minimum
        u = (C - p[1]) * (Ls / 16) ** (1 / np.exp(p[0]))
        M = np.stack([u ** k for k in range(order + 1)], 1) / e[:, None]
        b, *_ = np.linalg.lstsq(M, y / e, rcond=None)
        return ((M @ b - y / e) ** 2).sum(), b
    r = minimize(lambda p: chi2(p)[0], [np.log(best[1]), best[2]], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-4))
    if r.fun < best[0] and nus[0] <= np.exp(r.x[0]) <= nus[-1] and ccs[0] <= r.x[1] <= ccs[-1]:
        best = (r.fun, float(np.exp(r.x[0])), float(r.x[1]), chi2(r.x)[1])
    return best


y0 = np.asarray([lng[k].mean() for k in keys]); e0 = np.asarray([lng[k].std(ddof=1) / np.sqrt(len(lng[k])) for k in keys])
rng = np.random.default_rng(1)
out = dict(window=o.window, half=o.half, band=band, points=[dict(c=k[0], L=k[1], mean=float(lng[k].mean()),
           se=float(lng[k].std(ddof=1) / np.sqrt(len(lng[k]))), n=len(lng[k]), values=lng[k].tolist()) for k in sorted(lng)], fits=[])
print("order | chi2 / dof | nu (16-84%) | c_c in % (16-84%) | ln g_c")
for order in (1, 2, 3):
    dof = len(keys) - order - 3
    if dof < 1:
        continue
    chi, nu, cc, b = fit(y0, e0, order)
    bs = []
    for _ in range(o.boot):
        yb = np.empty(len(keys))
        pick = {}  # the same resampled indices for all fractions of one group at one size
        for j, k in enumerate(keys):
            v = lng[k]
            idx = pick.setdefault((group[k[0]], k[1]), rng.integers(0, 10 ** 6, 256))
            yb[j] = v[idx[:len(v)] % len(v)].mean()
        bs.append(fit(yb, e0, order)[1:3])
    bs = np.asarray(bs) if bs else np.full((1, 2), np.nan)
    q = lambda v: (float(np.percentile(v, 16)), float(np.percentile(v, 84)))
    print(f"  {order}   | {chi:5.1f} / {dof} | {nu:.2f} ({q(bs[:, 0])[0]:.2f}-{q(bs[:, 0])[1]:.2f}) | {cc:.3f} ({q(bs[:, 1])[0]:.3f}-{q(bs[:, 1])[1]:.3f}) | {b[0]:+.2f}")
    out["fits"].append(dict(order=order, chi2=float(chi), dof=dof, nu=float(nu), nu_ci=q(bs[:, 0]), cc=float(cc), cc_ci=q(bs[:, 1]), coef=b.tolist()))
if o.out:
    json.dump(out, open(o.out, "w", encoding="utf-8"), indent=1)
