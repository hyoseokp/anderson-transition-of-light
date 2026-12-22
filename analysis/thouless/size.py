"""Thouless number at 2.0% in cubes of 16a and 24a from the single lines, beside exp<ln g> of the transmission runs."""
import json, sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
S = sys.argv[1]; dec = json.load(open(S + "/thouless/decay.json")); ph = json.load(open("analysis/phase.json", encoding="utf-8"))
xs, D = np.array(dec["2"]["x"]), np.array(dec["2"]["dos"])
sets = {16: (json.load(open(S + "/thouless/lines_1e-05_loc16b_1220a.json"))["2.0"], 8. ** 3), 24: (json.load(open(S + "/thouless/lines_1e-05.json"))["2.0"], 12. ** 3)}
edges = np.arange(.988, 1.0245, .003); out = dict(edges=edges.tolist())
print("band a/lam        | 16a: lines  e-fold   Thouless [q1,q3]      g  | 24a: lines  e-fold   Thouless [q1,q3]      g  | ratio 24a/16a: Thouless, g")
rng = np.random.default_rng(0)
for lo, hi in zip(edges[:-1], edges[1:]):
    line = f"{lo/2:.4f}-{hi/2:.4f} |"; th = {}
    for L, (srcs, V) in sets.items():
        x = np.concatenate([s["x"] for s in srcs]); k = np.maximum(np.concatenate([s["kappa"] for s in srcs]), 0); m = (x >= lo) & (x < hi)
        Dm = np.interp((lo + hi) / 2, xs, D); g = np.exp(np.interp((lo + hi) / 2, xs, np.array(ph["spectra"]["2"][str(L)]["mean"])))
        if m.sum() < 3: line += f" {m.sum():5d}      -        -                 {g:7.4f} |"; th[L] = (np.nan, g, 0, []); continue
        f = lambda v: v / np.pi * Dm * V; med = np.median(k[m])
        boot = [np.median(rng.choice(k[m], m.sum())) for _ in range(400)]
        line += f" {m.sum():5d} {1/(2*max(med,1e-12)):8.0f}  {f(med):7.4f} [{f(np.percentile(k[m],25)):.4f},{f(np.percentile(k[m],75)):.4f}] {g:7.4f} |"
        th[L] = (f(med), g, int(m.sum()), [f(np.percentile(boot, 16)), f(np.percentile(boot, 84))])
    print(line + f"  {th[24][0]/th[16][0]:6.2f}  {th[24][1]/th[16][1]:6.2f}")
    out[f"{lo:.3f}"] = {str(L): dict(th=v[0], g=v[1], n=v[2], ci=v[3]) for L, v in th.items()}
json.dump(out, open(S + "/thouless/size.json", "w"))
