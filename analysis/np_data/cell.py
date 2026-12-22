"""Permittivity of one cubic cell (20 x 20 x 20 Yee cells) of the perfect crystal, cut from the middle of the 8a slab
of the reference run (same voxel rule as every production run): eps at the Ex, Ey, Ez points."""
import json, sys, numpy as np, torchfdtd as tf
from pathlib import Path
from torchfdtd.solver import field_axes
sys.path.insert(0, ".")  # run from the root of the repository
from vacancy_fdtd import solver, jobs, structures, voxels
out = sys.argv[1]
rd = Path("structures/perfect"); spec = json.load(open("specs/perfect.json", encoding="utf-8"))
c = {**json.load(open(spec["base"], encoding="utf-8")), **spec["grid"], "device": "cpu"}
for case, L, i in jobs.tasks_of(spec):
    if case["id"] == "DP40" and L == 4: break
job = dict(jobs.job_of(spec, case, L, i)); design = {**case, "geometry_dir": str(rd / "geom")}
print("case", case["id"], "L", L, "job", job["id"], "W", job["W"], "design keys", sorted(design)[:12])
p = solver.project(tf, c, job, design)
eps, fill, sha = voxels.grid(p.region, design, job, c)
ax = {comp: [np.asarray(v, float) for v in field_axes(p.region, comp)] for comp in voxels.COMPONENTS}
dx = ax["Ex"][0][1] - ax["Ex"][0][0]
print("eps", eps.shape, "fill", round(fill, 4), "dx", dx, "sha", sha[:12])
for comp in voxels.COMPONENTS: print(comp, "first points / dx:", [round(float(v[0] / dx), 3) for v in ax[comp]], "n", [len(v) for v in ax[comp]])
n = int(round(.5 / dx)); z = ax["Ez"][2]; k0 = int(np.argmin(abs(z + .5 * dx)))  # the z index nearest the slab centre
k0 -= k0 % 1
cell = eps[:n, :n, k0:k0 + n, :].astype(float)
same = lambda a, b: bool(np.array_equal(a, b))
print("periodic in x, y, z:", same(cell, eps[n:2 * n, :n, k0:k0 + n]), same(cell, eps[:n, n:2 * n, k0:k0 + n]), same(cell, eps[:n, :n, k0 + n:k0 + 2 * n]), same(cell, eps[:n, :n, k0 - n:k0]))
h = n // 2; roll = lambda a, s: np.roll(a, s, (0, 1, 2))
print("fcc translations:", same(cell, roll(cell, (0, h, h))), same(cell, roll(cell, (h, 0, h))), same(cell, roll(cell, (h, h, 0))), "| fill of the cell per component", [round(float((cell[..., j] > 1).mean()), 4) for j in range(3)])
np.savez(out, eps=cell, dx=dx, k0=k0, sha=sha)
