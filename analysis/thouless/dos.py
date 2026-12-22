"""Density of states of the impurity band from the runs of mode1 (16a, dipoles at random points of the solid and of the air,
random component): states per um^3 per (1/um) = 8 pi x^2 [f eps <ldos>_solid + (1 - f) <ldos>_air]."""
import json, sys, numpy as np
from scipy.integrate import trapezoid
sys.stdout.reconfigure(encoding="utf-8")
EPS, NV = 3.6 ** 2, {"MD075": .0075, "MD125": .0125, "MD200": .02}
rows = json.load(open("rows/mode1.json", encoding="utf-8"))["rows"]
out = {}
for fam, c in NV.items():
    rs = [r for r in rows if r["case"].startswith(fam)]
    x = np.array(rs[0]["x"]); f = np.mean([r["fill"] for r in rs])
    q = {k: np.array([r["ldos"] for r in rs if r["kind"] == k]) for k in ("solid", "air")}
    dos = 8 * np.pi * x ** 2 * (f * EPS * q["solid"].mean(0) + (1 - f) * q["air"].mean(0))
    # spread between sources: bootstrap over the 12 + 12 sources
    rng = np.random.default_rng(0); tot = []
    for _ in range(400):
        i, j = rng.integers(12, size=12), rng.integers(12, size=12)
        tot.append(trapezoid(8 * np.pi * x ** 2 * (f * EPS * q["solid"][i].mean(0) + (1 - f) * q["air"][j].mean(0)), x))
    n = trapezoid(dos, x); nvac = c / .01 * 2111 / 12 ** 3  # removed rods per um^3 (2,111 in the 24a slab at 1.0%)
    cum = np.cumsum(dos) * (x[1] - x[0]); 
    print(fam, f"fill {f:.3f} x {x[0]}..{x[-1]:.4f}  states/um^3 {n:.2f} (bootstrap 16-84%: {np.percentile(tot,16):.2f}-{np.percentile(tot,84):.2f})  vacancies/um^3 {nvac:.3f}  states per vacancy {n/nvac:.2f}",
          f" solid part {trapezoid(8*np.pi*x**2*f*EPS*q['solid'].mean(0),x)/n:.2f}",
          " band 5/50/95%:", " ".join(f"{x[np.searchsorted(cum, p*cum[-1])]:.4f}" for p in (.05, .5, .95)))
    # smoothed over 0.004 (the ring-down bands)
    k = int(round(.004 / (x[1] - x[0]))); sm = np.convolve(dos, np.ones(k) / k, "same")
    for xc in (.989, .9905, .993, .997, 1.001, 1.005, 1.006, 1.009, 1.013, 1.017, 1.021, 1.0215):
        print(f"    x {xc:.4f}  DOS {sm[np.argmin(abs(x-xc))]:8.2f} /um^3/(1/um)   edge values negative? {dos.min():.3g}")
    out[fam] = dict(x=x.tolist(), dos=dos.tolist(), smooth=sm.tolist(), states=n, per_vacancy=n / nvac, lo=float(np.percentile(tot, 16)), hi=float(np.percentile(tot, 84)))
json.dump(out, open(sys.argv[1], "w"))
