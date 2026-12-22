"""Paired comparison of two calculations of the same structures (same family index and size).

    python analysis/paired.py rowsA.json:familyA[:run] rowsB.json:familyB[:run] [--at 0.503[,CENTREB]] [--half 0.002] [--skip 0.0001]

Prints, per size, the mean and standard error of ln g(A) - ln g(B) of each sample (window as in scaling.py), the same
for the bin at the centre and for the whole band (0.006 below to 0.007 above the centre), the rms difference bin by bin,
and the late growth where the rows hold it. The run is needed where one file holds several runs with the same family
(control_rows.json). Two grids have their band at different frequencies: --at 0.5076,0.503 puts the window of A at the
first and that of B at the second and compares bins at the same distance from their centre.
"""
import argparse, json, numpy as np

A = .5
p = argparse.ArgumentParser()
p.add_argument("a"); p.add_argument("b")
p.add_argument("--at", default="0.503")
p.add_argument("--half", type=float, default=.002)
p.add_argument("--skip", type=float, default=.0001)
o = p.parse_args(); ca, cb = (float(v) for v in (o.at.split(",") * 2)[:2])


def load(arg):
    path, rest = arg.split(".json:", 1); fam, _, run = rest.partition(":")
    rows = [r for r in json.load(open(path + ".json", encoding="utf-8"))["rows"] if r["case"] == fam and (not run or r.get("run") == run)]
    out = {(r["L"], r["index"]): r for r in rows}; assert len(out) == len(rows), f"{arg}: more than one run, name it as FILE:FAMILY:RUN"
    return out


ra, rb = load(o.a), load(o.b)
out = {}
for L in sorted({k[0] for k in ra} & {k[0] for k in rb}):
    idx = sorted(i for (l, i) in ra if l == L and (L, i) in rb)
    x, y = (np.asarray(r[L, idx[0]]["x"]) * A for r in (ra, rb)); s = int(np.abs(y - cb).argmin()) - int(np.abs(x - ca).argmin())  # bins between the two centres
    ia = np.arange(max(0, -s), min(len(x), len(y) - s)); x, y = x[ia], y[ia + s]; assert np.allclose(x - ca, y - cb, atol=1e-6), "different frequency steps"
    win = (np.abs(x - ca) <= o.half + 1e-9) & (np.abs(x - ca) > o.skip + 1e-9)
    mid = int(np.argmin(np.abs(x - ca))); band = (x - ca >= -.006 - 1e-9) & (x - ca <= .007 + 1e-9)
    la = np.log(np.clip(np.asarray([ra[L, i]["T"] for i in idx])[:, ia], 1e-300, None))
    lb = np.log(np.clip(np.asarray([rb[L, i]["T"] for i in idx])[:, ia + s], 1e-300, None))
    d = la - lb + 2 * np.log(x / y); n = len(idx); se = lambda v: v.std(ddof=1) / np.sqrt(n)
    w, m, b = d[:, win].mean(1), d[:, mid], d[:, band].mean(1)
    ga = [ra[L, i].get("late_growth") or 0 for i in idx]; gb = [rb[L, i].get("late_growth") or 0 for i in idx]
    ta, tb = (np.mean([r[L, i].get("seconds", np.nan) for i in idx]) for r in (ra, rb))
    print(f"L = {2 * L:.0f}a, {n} pairs | window: {w.mean():+.3f} +- {se(w):.3f} | centre bin: {m.mean():+.3f} +- {se(m):.3f} | whole band: {b.mean():+.3f} +- {se(b):.3f}"
          f" | rms bin by bin in the window {np.sqrt((d[:, win] ** 2).mean()):.2f} | <ln T> window A {la[:, win].mean():+.3f}, B {lb[:, win].mean():+.3f}"
          + "".join(f" | growth > 1.05: {n} {sum(v > 1.05 for v in g)} (max {max(g):.3g})" for n, g in (("A", ga), ("B", gb)) if max(g)) + (f" | seconds A {ta:.0f}, B {tb:.0f}" if np.isfinite(ta + tb) else ""))
    out[2 * L] = (w.mean(), se(w))
ls = sorted(out)
if len(ls) > 1:
    v = np.asarray([out[l][0] for l in ls]); s = np.asarray([out[l][1] for l in ls]); lx = np.log(ls)
    wt = 1 / s ** 2; xb = (wt * lx).sum() / wt.sum(); den = (wt * (lx - xb) ** 2).sum()
    print(f"trend of the window difference with ln L: {(wt * (lx - xb) * v).sum() / den:+.3f} +- {1 / np.sqrt(den):.3f}; weighted mean {(wt * v).sum() / wt.sum():+.3f} +- {1 / np.sqrt(wt.sum()):.3f}")
