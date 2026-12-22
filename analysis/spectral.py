"""<ln g> against frequency for each vacancy fraction and cube size (fixed-lattice set), mobility edges in frequency.

    python analysis/spectral.py OUT.json
"""
import sys, json, numpy as np

A = .5
ROWS = json.load(open("analysis/data/merged_rows.json", encoding="utf-8"))["rows"]  # written by merge.py
RUNS = {f"{c:g}": f"C{round(c * 100):03d}" for c in (0.75, 0.9, 1, 1.1, 1.2, 1.25, 1.3, 1.4, 1.5, 1.75, 2, 2.5)}
RUNS = {c: fam for c, fam in RUNS.items() if any(r["case"] == fam for r in ROWS)}
out = {}
for c, fam in RUNS.items():
    for L in (4, 6, 8, 12):
        sel = sorted((r for r in ROWS if r["case"] == fam and r["L"] == L), key=lambda r: r["index"])
        if not sel:  # 24a exists at some fractions only
            continue
        x = np.asarray(sel[0]["x"]) * A; m = (x >= .492) & (x <= .514)
        N = 2 * np.pi * (L * np.asarray(sel[0]["x"])[m]) ** 2
        g = np.log(np.clip(np.asarray([np.asarray(r["T"])[m] for r in sel]), 1e-300, None) * N)
        out[f"{c}|{2 * L}"] = dict(x=x[m].tolist(), mean=g.mean(0).tolist(), se=(g.std(0, ddof=1) / np.sqrt(len(sel))).tolist(), n=len(sel), lng=g.tolist())
json.dump(out, open(sys.argv[1], "w"))
print("slope of <ln g> against ln L per frequency bin (three sizes); '+' conducting, '-' localized, '.' within 1.5 se")
xs = np.asarray(out["1|8"]["x"])
print("a/lambda   " + " ".join(f"{v:.3f}"[1:] for v in xs[::2]))
for c in RUNS:
    M = np.asarray([out[f"{c}|{s}"]["mean"] for s in (8, 12, 16)]); S = np.asarray([out[f"{c}|{s}"]["se"] for s in (8, 12, 16)])
    lx = np.log([8, 12, 16]); slope = []; err = []
    for j in range(M.shape[1]):
        w = 1 / S[:, j] ** 2; xb = (w * lx).sum() / w.sum(); den = (w * (lx - xb) ** 2).sum()
        slope.append((w * (lx - xb) * M[:, j]).sum() / den); err.append(1 / np.sqrt(den))
    slope, err = np.asarray(slope), np.asarray(err)
    print(f"{float(c):5.2f}%     " + " ".join(("  + " if s > 1.5 * e else "  - " if s < -1.5 * e else "  . ") for s, e in zip(slope[::2], err[::2])))
    out[f"slope|{c}"] = dict(slope=slope.tolist(), err=err.tolist())
print("<ln g> at 16a per bin")
for c in RUNS: print(f"{float(c):5.2f}%     " + " ".join(f"{v:4.0f}" if v < -9.5 else f"{v:4.1f}" for v in np.asarray(out[f"{c}|16"]["mean"])[::2]))
json.dump(out, open(sys.argv[1], "w"))
