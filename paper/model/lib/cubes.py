"""ln g of new random cubes in the model of coupled vacancy states.

    python lib/cubes.py L C COUNT --out FILE.npz [--first 0] [--detunings=-0.4,0.2,...] [--model full]

L: side in units of a, C: concentration in percent, detunings in percent of the defect mode frequency (steps of 0.1).
Models: full (that of the article), noshift (all vacancies at the level of a single one), nothree (without the terms of a third vacancy),
iso (couplings +-V0 exp(-r/xi) with the sign of the true ones), exp (-V0 exp(-r/xi) for all). Cubes of up to 900 vacancies are solved
densely, larger ones by block elimination on the CPU. The random numbers of cube i have the seed [11, L, i, 1000 C]."""
import argparse
import math
import os
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matrices as H
from elimination import Sys, prep

NODE = np.array([[0, 0, 0], [0, 4, 4], [4, 0, 4], [4, 4, 0]])  # centers of the rods in units of a/8: NODE + SG
XI = .41  # decay length of the field of a vacancy
AL0 = float(H.tables()["al0"]); L0 = float(H.lam_of(AL0)); K0 = math.sqrt(L0)
lam = lambda al: float(H.lam_of(al)) / L0
ln_modes = lambda L, al: np.log(2 * np.pi * (L * np.asarray(al)) ** 2)  # ln N


def place(k, L):
    """rod numbers 0 ... 16 L^3 - 1 -> centers and directions"""
    k, d = np.divmod(k, 4); k, b = np.divmod(k, 4)
    p = np.stack([k % L, k // L % L, k // L ** 2], 1) * 8 + NODE[b] + H.SG[d]
    return (p % (8 * L)) / 8 - L / 2, d.astype(np.int8)


def cube(L, c, seed):
    """A fraction c of the rods of a slab that is 2a longer on each side is removed; those inside the cube are returned."""
    rng = np.random.default_rng(seed); n, m = 16 * L ** 3, 60 * L ** 2
    k = int(rng.hypergeometric(n, m, round(c * (n + m))))
    return place(np.sort(rng.choice(n, k, replace=False)), L)


def matrices(pos, rod, L, model="full"):
    if model in ("full", "noshift", "nothree"):
        A, S = H.lcao(pos, rod, L, 4.); d = S.diagonal()
        if model == "noshift":
            S = (S + sp.diags(1 - d)).tocsr()
        if model == "nothree":
            i, j, r = H.pairs(pos, rod, L, 4.); S = (sp.diags(d) + sp.csr_matrix((H.tables()["S2"][r], (j, i)), A.shape)).tocsr()
        return A, S
    t = H.tables(); n = len(pos); one = sp.identity(n, format="csr"); i, j, r = H.pairs(pos, rod, L, 4.)
    x = np.exp(-t["r"] / XI); T = t["A2"] - t["S2"]; k = (t["r"] > .9) & (t["r"] < 4)
    V0 = math.sqrt((T[k] ** 2).sum() / (x[k] ** 2).sum())  # same sum of squares as the true couplings
    O = sp.csr_matrix((V0 * x[r] * (np.sign(T[r]) if model == "iso" else -1.), (j, i)), (n, n))
    return (one + (O + O.T) / 2).tocsr(), one


def ln_g(A, S, pos, rod, L, al):
    """ln g at the frequencies al (a/lambda)"""
    u, gi, go = H.surface(pos, rod, L); s = np.abs(u).max(); al = np.asarray(al, float)
    const = 2 * math.log(s) + math.log(K0 / (H.NA * L) ** 2) + ln_modes(L, al)
    if len(pos) < 900:
        A, S, G = A.toarray(), S.toarray(), 1j * np.diag(gi + go)
        return np.array([math.log((go * abs(np.linalg.solve(lam(x) * S - A + G, (u / s).astype(complex))) ** 2).sum()) for x in al]) + const
    q = Sys(prep(A, S, np.asarray(pos)[:, 2], gi, go, u / s, layer=4. if L >= 24 else 2.7), False, "c8")
    return np.array([q.col(lam(x))[0] for x in al]) + const


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("L", type=int); p.add_argument("c", type=float); p.add_argument("count", type=int)
    p.add_argument("--first", type=int, default=0); p.add_argument("--model", default="full"); p.add_argument("--out", required=True)
    p.add_argument("--detunings", default="-0.4,-0.3,-0.2,-0.1,0.1,0.2,0.3,0.4"); o = p.parse_args()
    d = np.array([float(v) for v in o.detunings.split(",")]); al = .503 + d * 5e-3; r = []
    for i in range(o.first, o.first + o.count):
        pos, rod = cube(o.L, o.c / 100, [11, o.L, i, int(round(1000 * o.c))]); r.append(ln_g(*matrices(pos, rod, o.L, o.model), pos, rod, o.L, al))
    r = np.array(r); np.savez(o.out, lng=r, detuning=d, L=o.L, c=o.c, first=o.first)
    print("mean ln g", dict(zip(d.tolist(), r.mean(0).round(2).tolist())))
