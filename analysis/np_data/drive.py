"""Band diagram along X-U-L-G-X-W-K (bands of the primitive cell) and the density of states from a shifted grid of
N^3 points of the cubic zone (each run gives the lines of four fcc points; the grid is reduced by the cubic symmetry)."""
import json, sys, time, itertools, numpy as np
sys.path.insert(0, sys.argv[1]); from bloch import run, lines
sys.stdout.reconfigure(encoding="utf-8")
cell, out, STEPS, PER, N = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
eps = np.load(cell)["eps"]; n = eps.shape[0]; rng = np.random.default_rng(7); t0 = time.time()
P = dict(X=(1, 0, 0), U=(1, .25, .25), L=(.5, .5, .5), G=(0, 0, 0), W=(1, .5, 0), K=(.75, .75, 0))
path = ["X", "U", "L", "G", "X", "W", "K"]; ks, ticks, s = [], [0.], 0.
for a, b in zip(path[:-1], path[1:]):
    A, B = np.array(P[a], float), np.array(P[b], float)
    for i in range(PER + (b == path[-1])):
        ks.append((s + i / PER * np.linalg.norm(B - A), (A + (B - A) * i / PER).tolist()))
    s += np.linalg.norm(B - A); ticks.append(s)
bands = []
for d, k in ks:
    dt, y = run(eps, np.array(k), STEPS, rng); f, w, _ = lines(y, dt, .03 / n, .9 / n)
    bands.append(dict(s=d, k=k, f=(f * n).tolist(), w=w.tolist()))
    print(f"path {d:.3f} k {np.round(k, 3)} {len(f)} lines, first {np.round(f[:5] * n, 4)}  [{time.time() - t0:.0f}s]", flush=True)
json.dump(dict(path=path, ticks=ticks, bands=bands), open(out, "w"))
comp = (np.arange(N // 2) + .5) / N; grid = []
for t in itertools.combinations_with_replacement(comp, 3):
    weight = len(set(itertools.permutations(t))) * 8  # sign changes x permutations (no component is zero)
    dt, y = run(eps, np.array(t[::-1]), STEPS, rng, project=False, nsrc=12, nprobe=12); f, w, _ = lines(y, dt, .03 / n, .9 / n)
    grid.append(dict(k=list(t[::-1]), weight=weight, f=(f * n).tolist()))
    print(f"grid k {np.round(t[::-1], 3)} weight {weight} lines {len(f)} below 0.45: {(f * n < .45).sum()}  0.45-0.57: {((f * n > .45) & (f * n < .57)).sum()}  [{time.time() - t0:.0f}s]", flush=True)
    json.dump(dict(path=path, ticks=ticks, bands=bands, grid=grid, N=N), open(out, "w"))
print("weights sum", sum(g["weight"] for g in grid), "of", N ** 3)
