"""Lines of the detuning runs (pairdet): sub-bin frequency (parabola on ln spectrum), share of each line's
intensity in the two sites (Voronoi split within R of either centre) and in the whole box. Output JSON."""
import sys, json, math
import numpy as np
sys.path.insert(0, ".")
from vacancy_fdtd.movie import unpack
A_UM = .5
rows = json.load(open("rows/pairdet.json", encoding="utf-8"))["rows"]
cA, cB = np.array([-0.2353, -1.0479, 0.2214]), np.array([0.5484, -4.3810, 0.6875])  # a, from loc125c (pairs_all)
R = float(sys.argv[2]) if len(sys.argv) > 2 else 2.5
out = {}
for r in rows:
    v = r["volume"]; b = v["bands"][0]
    x, sp = np.asarray(b["x"]), np.asarray(b["spectrum"])
    X, Y, Z = (np.asarray(v[k], float) / A_UM for k in ("x_um", "y_um", "z_um"))
    yy, zz, xx = np.meshgrid(Y, Z, X, indexing="ij")
    P = np.stack([xx, yy, zz], -1)
    dA, dB = np.linalg.norm(P - cA, axis=-1), np.linalg.norm(P - cB, axis=-1)
    inA, inB = (dA <= dB) & (dA <= R), (dB < dA) & (dB <= R)
    lines = []
    for q, (lx, env, top) in enumerate(zip(b["line_x"], b["line_env"], b["line_top"])):
        n = int(np.argmin(np.abs(x - lx)))
        l0, l1, l2 = np.log(sp[n - 1:n + 2])
        d = .5 * (l0 - l2) / (l0 - 2 * l1 + l2)  # parabola vertex, in comb steps
        f = .5 * (x[n] + d * (x[1] - x[0]))
        u = unpack(env, np.uint8, tuple(v["shape"])).astype(float)
        I = np.where(u > 0, 10 ** (top + (u / 255 - 1) * v["decades"]), 0.)
        tot, a_, b_ = I.sum(), I[inA].sum(), I[inB].sum()
        lines.append(dict(f=float(f), comb=float(.5 * x[n]), shift_bins=float(d), peak=float(sp[n]), A=float(a_ / tot), B=float(b_ / tot),
                          shareA=float(a_ / (a_ + b_)), rms=float(b["line_rms"][q]), pv=float(b["line_pv"][q])))
    out[r["case"].split("-")[0]] = lines
json.dump(out, open(sys.argv[1], "w"), indent=1)
for k, ls in out.items():
    print(k, " | ".join(f"{l['f']:.6f} pk {l['peak']:.1e} A {l['A']:.2f} B {l['B']:.2f}" for l in sorted(ls, key=lambda l: -l["f"])))
