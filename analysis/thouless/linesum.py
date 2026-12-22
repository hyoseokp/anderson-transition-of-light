import json, sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
S = sys.argv[1]; d = json.load(open(S + "/thouless/lines_1e-05.json")); dec = json.load(open(S + "/thouless/decay.json")); V = 12. ** 3
out = {}
for c, key in (("2.0", "2"), ("1.0", "1")):
    srcs = d[c]; x = np.concatenate([s["x"] for s in srcs]); k = np.concatenate([s["kappa"] for s in srcs]); dk = np.concatenate([s["dkappa"] for s in srcs]); a = np.concatenate([np.array(s["amp"]) / max(s["amp"]) for s in srcs]); T = srcs[0]["T"]
    xs, D, g = np.array(dec[key]["x"]), np.array(dec[key]["dos"]), np.array(dec[key]["g"])
    print(f"\nc {c}%: {len(x)} lines from {len(srcs)} sources, T {T:.0f} periods. FWHM (1/um) = kappa/pi; Thouless = FWHM x DOS x V")
    edges = np.arange(.988, 1.0245, .003); rowsout = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x < hi)
        if m.sum() < 3: print(f"  {lo:.3f}-{hi:.3f} (a/lam {lo/2:.4f}-{hi/2:.4f}): {m.sum()} lines"); continue
        kk = np.maximum(k[m], 0); med, q1, q3 = np.median(kk), np.percentile(kk, 25), np.percentile(kk, 75)
        Dm, gm = np.interp((lo + hi) / 2, xs, D), np.exp(np.interp((lo + hi) / 2, xs, np.log(g)))
        th = lambda v: v / np.pi * Dm * V
        res = (k[m] > 3 * np.maximum(dk[m], .02 / T)).sum()
        print(f"  {lo:.3f}-{hi:.3f} (a/lam {lo/2:.4f}-{hi/2:.4f}): {m.sum():3d} lines, decay resolved {res:3d} | energy e-fold median {1/(2*max(med,1e-12)):>11,.0f} periods  Q {np.pi*(lo+hi)/2/max(med,1e-12):.1e} | Thouless {th(med):.4f} [{th(q1):.4f},{th(q3):.4f}] mean-rate {th(kk.mean()):.4f} | g(24a) {gm:.4f}")
        rowsout.append(dict(lo=lo, hi=hi, n=int(m.sum()), th=float(th(med)), q1=float(th(q1)), q3=float(th(q3)), g=float(gm), efold=float(1 / (2 * max(med, 1e-12)))))
    out[key] = dict(rows=rowsout, x=x.tolist(), kappa=k.tolist(), dkappa=dk.tolist(), amp=a.tolist(), T=T)
json.dump(out, open(S + "/thouless/linesum.json", "w"))
