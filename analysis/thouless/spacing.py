"""Spacing statistics of the lines seen from one source: ratio r = min(s, s')/max(s, s') of neighbouring spacings
(Poisson 0.386, GOE 0.531; no unfolding needed) and the line-by-line ratio width / spacing to the nearest line."""
import json, sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
S = sys.argv[1]; d = json.load(open(S + "/thouless/lines_1e-05.json")); out = {}
for c in ("2.0", "1.0"):
    print(f"\nc {c}%")
    for name, sel in (("off the level (|a/lam - 0.5030| > 0.002)", lambda x: abs(x - 1.006) > .004), ("level band (|a/lam - 0.5030| < 0.002)", lambda x: abs(x - 1.006) <= .004), ("all", lambda x: x > 0)):
        r, gi, s_all = [], [], []
        for s in d[c]:
            x, k, a = np.array(s["x"]), np.array(s["kappa"]), np.array(s["amp"]); o = np.argsort(x); x, k = x[o], np.maximum(k[o], 0)
            m = sel(x) & (x > .988) & (x < 1.024)
            # runs of consecutive selected lines
            idx = np.flatnonzero(m)
            for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                if len(run) < 3: continue
                sp = np.diff(x[run]); r += list(np.minimum(sp[:-1], sp[1:]) / np.maximum(sp[:-1], sp[1:]))
                near = np.minimum(np.r_[np.inf, sp], np.r_[sp, np.inf]); gi += list(k[run] / np.pi / near); s_all += list(sp / sp.mean())
        r, gi, s_all = np.array(r), np.array(gi), np.array(s_all)
        if len(r) < 5: print(f"  {name}: too few ({len(r)})"); continue
        boot = [np.random.default_rng(i).choice(r, len(r)).mean() for i in range(400)]
        print(f"  {name}: {len(r)} ratios, <r> = {r.mean():.3f} ± {np.std(boot):.3f} (Poisson 0.386, GOE 0.531) | P(s < 0.25 mean) = {(s_all < .25).mean():.2f} (Poisson 0.22, GOE 0.05) | width/nearest spacing: mean {gi.mean():.3f} median {np.median(gi):.4f}, share below 1: {(gi < 1).mean():.2f}")
        out[f"{c}|{name[:3]}"] = dict(r=r.tolist(), s=s_all.tolist(), g=gi.tolist())
json.dump(out, open(S + "/thouless/spacing.json", "w"))
