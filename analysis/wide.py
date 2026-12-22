"""Wide-range data of Fig. 1(c) and 1(d): <ln g> of the 16a cubes and the density of states, on frequency and vacancy concentration.

    python analysis/wide.py analysis/data/merged_rows.json --out analysis/wide.json

lng  mean over the samples of ln g = ln(2 pi (L / lambda)^2 T) at 16a, T clipped at 1e-9 as in phase.py, for
     every concentration of the rows. Below about -10 the value is the single-precision floor, not a transmission.
dos  states per a^3 and per unit a/lambda, 0.25 * 8 pi x^2 [f eps <ldos>_solid + (1 - f) <ldos>_air] with x = 1/lambda in
     1/um and the local density of states relative to vacuum averaged over the dipoles of DOS (concentration in percent,
     run, family), smoothed with a Gaussian of SIGMA in a/lambda; lo and hi are the 16% and 84% points of a bootstrap
     over the dipoles of either kind.
"""
import argparse, json
import numpy as np

A, EPS, SIGMA, SIZE = .5, 3.6 ** 2, .0015, 8
DOS = (1., "dos100", "DR1")

p = argparse.ArgumentParser(); p.add_argument("rows"); p.add_argument("--out", required=True); o = p.parse_args()
rows = json.load(open(o.rows, encoding="utf-8"))["rows"]; cs = sorted({int(r["case"][1:]) / 100 for r in rows}); x = np.asarray(rows[0]["x"]); lng, n = [], []
for c in cs:
    T = np.asarray([r["T"] for r in rows if r["case"] == f"C{round(c * 100):03d}" and r["L"] == SIZE], float)
    lng.append((np.log(np.clip(T, 1e-9, None)) + np.log(2 * np.pi * (SIZE * x) ** 2)).mean(0).round(4).tolist()); n.append(len(T))
c, run, fam = DOS; rs = json.load(open(f"analysis/np_data/{run}_rows.json", encoding="utf-8"))["rows"]; rs = [r for r in rs if "ldos" in r and r["case"].split("-")[0] == fam]
xd = np.asarray(rs[0]["x"]); fill = np.mean([r["fill"] for r in rs]); q = {k: np.asarray([r["ldos"] for r in rs if r["kind"] == k]) for k in ("solid", "air")}
k = int(round(4 * SIGMA / ((xd[1] - xd[0]) * A))); ker = np.exp(-.5 * (np.arange(-k, k + 1) * (xd[1] - xd[0]) * A / SIGMA) ** 2); ker /= ker.sum()
make = lambda so, ai: np.convolve(.25 * 8 * np.pi * xd ** 2 * (fill * EPS * so.mean(0) + (1 - fill) * ai.mean(0)), ker, "same")[k:-k]
rng = np.random.default_rng(0); ns, na = len(q["solid"]), len(q["air"])
boot = np.asarray([make(q["solid"][rng.integers(ns, size=ns)], q["air"][rng.integers(na, size=na)]) for _ in range(400)])
dos = dict(c=c, f=(xd[k:-k] * A).round(6).tolist(), dos=make(q["solid"], q["air"]).round(4).tolist(), lo=np.percentile(boot, 16, 0).round(4).tolist(),
           hi=np.percentile(boot, 84, 0).round(4).tolist(), dipoles=[ns, na], source=f"{run}:{fam}")
json.dump(dict(size=2 * SIZE, f=(x * A).round(6).tolist(), c=cs, samples=n, lng=lng, sigma=SIGMA, dos=dos), open(o.out, "w"))
print("lng:", len(cs), "concentrations, samples", sorted(set(n)), "a/lambda", x[0] * A, "-", x[-1] * A); print(f"dos c {c:g}%: {ns} + {na} dipoles, a/lambda {dos['f'][0]}-{dos['f'][-1]}")
