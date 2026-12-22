"""Concentration at which <ln g> is the same for two sizes, for every pair of sizes.

    python analysis/crossings.py analysis/fits/main.json crossings.json crossings.tex

The difference of <ln g> between two sizes at c <= 1.5% is fitted by a weighted quadratic; the crossing is the root at which it rises.
Resampling as in scaling.py: samples of one size are drawn with replacement, with the same draw at the nested concentrations."""
import json, sys, itertools, numpy as np
NESTED = (.75, .9, 1, 1.25, 1.5); P = json.load(open(sys.argv[1], encoding="utf-8"))["points"]; D = {(p["c"], int(p["L"])): np.array(p["values"]) for p in P if p["c"] <= 1.5}
SIZES = sorted({L for _, L in D}); rng = np.random.default_rng(0); BOOT = 4000; se = {k: v.std(ddof=1) / len(v) ** .5 for k, v in D.items()}
def crossing(M, a, b):
    c = np.array(sorted(q for q, L in M if L == a and (q, b) in M)); d = np.array([M[q, b] - M[q, a] for q in c]); w = np.array([1 / np.hypot(se[q, a], se[q, b]) for q in c]); p = np.polyfit(c, d, 2, w=w)
    r = [q.real for q in np.roots(p) if abs(q.imag) < 1e-9 and .5 < q.real < 1.8 and np.polyval(np.polyder(p), q.real) > 0]; return r[0] if r else np.nan
def draw():
    n = {L: rng.integers(0, len(D[1.0, L]), len(D[1.0, L])) for L in SIZES}
    return {(c, L): v[n[L] if c in NESTED else rng.integers(0, len(v), len(v))].mean() for (c, L), v in D.items()}
pairs = list(itertools.combinations(SIZES, 2)); best = np.array([crossing({k: v.mean() for k, v in D.items()}, *q) for q in pairs]); B = np.array([[crossing(M, *q) for q in pairs] for M in (draw() for _ in range(BOOT))])
out = [dict(pair=q, cc=float(m), ci=np.nanpercentile(b, [16, 84]).tolist(), none=float(np.isnan(b).mean())) for q, m, b in zip(pairs, best, B.T)]; mean = np.nanmean(B, 1)
res = dict(pairs=out, mean=float(best.mean()), mean_se=float(np.nanstd(mean)), spread=float(best.std(ddof=1)), range=[float(best.min()), float(best.max())]); json.dump(res, open(sys.argv[2], "w"), indent=1)
open(sys.argv[3], "w", newline="\n").write("\\\\\n".join(f"${a}a$ and ${b}a$ & {q['cc']:.2f} ({q['ci'][0]:.2f}--{q['ci'][1]:.2f})" for (a, b), q in zip(pairs, out)) + "\n")
print(open(sys.argv[3]).read(), {k: v for k, v in res.items() if k != "pairs"}, "combined", round(float(np.hypot(res["mean_se"], res["spread"])), 3), "| no crossing in", [round(q["none"], 3) for q in out])
