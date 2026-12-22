"""Table of resonant pairs in the 3D dipole records. For every source and band: each two of the kept spectral lines
whose beat (1 / splitting) shows in the frames; the volume is split in the two sets of voxels that oscillate in
antiphase at that period, and the share of each line on the two sets gives the mixing angle.

    python analysis/pair/pairs.py OUT.json ROWS.json [ROWS.json ...]"""
import itertools, json, sys, numpy as np
sys.path.insert(0, __file__.rsplit("pairs.py", 1)[0] or "."); import pair
sys.stdout.reconfigure(encoding="utf-8")
out, found = sys.argv[1], []
for path in sys.argv[2:]:
    for r in pair.load(path):
        v = r["volume"]; step = float(np.median(np.diff(v["kept"])))
        for band, b in enumerate(v["bands"]):
            if "env" not in b or not b.get("line_env"): continue
            t, I, tot = pair.frames(r, band); late = t >= 2000; keep = float(tot[late][-1] / tot[late][0]); span = float(t[late][-1] - t[late][0])
            maps = pair.line_maps(r, band); g = lambda f: float(np.exp(-((2 * f - b["center"]) / b["width"]) ** 2))
            x, s = .5 * np.array(b["x"]), np.array(b["spectrum"]); w = [float(s[abs(x - f).argmin()]) * g(f) for f, _ in maps]
            for i, j in itertools.combinations(range(len(maps)), 2):
                if min(w[i], w[j]) < .02 * max(w): continue
                split = abs(maps[i][0] - maps[j][0]); P0 = 1 / (2 * split)
                if not (3 * step <= P0 <= span / 2): continue  # the frames resolve the beat and hold two periods of it
                P, ps, val = pair.best_period(t, I, P0, span=.12, n=25); mean, osc, tt, sh = pair.oscillation(t, I, P)
                A, B, ref, ca, cb, R0 = pair.sites(r, mean, osc); eA = sh[:, A].sum(1); depth = float(eA.max() - eA.min())
                clean = float((abs(osc) ** 2).sum() * len(tt) / 2 / ((sh - mean[None]) ** 2).sum())  # part of the variation of the shares that is this beat
                (cA, rA), (cB, rB) = pair.radius(r, np.where(A, sh[int(eA.argmax())], 0)), pair.radius(r, np.where(B, sh[int(eA.argmin())], 0))
                Wa = r["W"] / .5; d = cA - cB; d[:2] -= Wa * np.round(d[:2] / Wa); a1, a2 = float(maps[i][1][A].sum()), float(maps[j][1][A].sum())
                if a1 < a2: i, j, a1, a2 = j, i, a2, a1  # line 1 is the one that sits more on A
                c2 = (a1 + (1 - a2)) / 2; th = float(np.arccos(np.sqrt(min(max(c2, .5), 1))))
                found.append(dict(run=path.split("/")[1], case=r["case"], index=r["index"], band=band, center=.5 * b["center"], f1=maps[i][0], f2=maps[j][0], split=split,
                                  period_lines=P0, period_frames=P, depth=depth, clean=clean, shareA=[float(eA.min()), float(eA.max())], line1_on_A=a1, line2_on_A=a2,
                                  theta_deg=float(np.degrees(th)), coupling=split * float(np.sin(2 * th)), detuning=split * float(np.cos(2 * th)), weights=[w[i] / max(w), w[j] / max(w)],
                                  rA=rA, rB=rB, R=float(np.linalg.norm(d)), cA=cA.tolist(), cB=cB.tolist(), kept=keep, cycles=span / P))
                q = found[-1]
                print(f"{q['run'][:8]} {q['case']}-{q['index']} b{band} {q['f1']:.5f}/{q['f2']:.5f} split {split:.2e} T lines {P0:6.0f} frames {P:6.0f} depth {depth:.2f} clean {clean:.2f} | line1 on A {a1:.2f} line2 on A {a2:.2f} theta {q['theta_deg']:4.1f} "
                      f"2t {q['coupling']:.2e} | R {q['R']:.1f}a rA {rA:.1f} rB {rB:.1f} | kept {keep:.2f} cycles {q['cycles']:.0f} w {q['weights'][0]:.2f}/{q['weights'][1]:.2f}", flush=True)
json.dump(found, open(out, "w"), indent=1); print(len(found), "candidate pairs ->", out)
