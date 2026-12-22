"""Density of states of the perfect crystal: shifted N^3 grid of the cubic zone, reduced by the cubic symmetry; every
grid point t stands for the four points t + G of the fcc zone (G = 0, x, y, z in units of 2 pi / a), each run with the
fcc projection so that lines of points related by symmetry are not merged. Equivalent G of one t are run once."""
import json, sys, time, itertools, numpy as np
sys.path.insert(0, sys.argv[1]); from bloch import run, lines
sys.stdout.reconfigure(encoding="utf-8")
cell, out, STEPS, N = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
eps = np.load(cell)["eps"]; n = eps.shape[0]; rng = np.random.default_rng(11); t0 = time.time(); grid = []
comp = (np.arange(N // 2) + .5) / N
for t in itertools.combinations_with_replacement(comp, 3):
    t = np.array(t[::-1]); weight = len(set(itertools.permutations(t))) * 8
    seen = {}
    for G in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)):
        k = t + G; key = tuple(np.round(np.sort(np.abs(k)), 6))  # same |components| in any order = same bands
        if key in seen: seen[key]["mult"] += 1; continue
        dt, y = run(eps, k, STEPS, rng, nsrc=8, nprobe=10); f, w, _ = lines(y, dt, .03 / n, .9 / n)
        seen[key] = dict(k=k.tolist(), weight=weight, mult=1, f=(f * n).tolist())
    grid += list(seen.values())
    print(f"t {np.round(t, 3)} weight {weight} runs {len(seen)} lines below 0.45: {[int((np.array(g['f']) < .45).sum()) for g in seen.values()]} in 0.45-0.56: {sum(int(((np.array(g['f']) > .45) & (np.array(g['f']) < .56)).sum()) for g in seen.values())} [{time.time() - t0:.0f}s]", flush=True)
    json.dump(dict(N=N, grid=grid), open(out, "w"))
print("done; weight sum", sum(g["weight"] * g["mult"] for g in grid), "of", 4 * N ** 3)
