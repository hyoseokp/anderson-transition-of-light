"""Tight-binding (Lifshitz) model of the vacancy band: identical sites on the bond midpoints of a diamond lattice,
hopping s*exp(-r/xi), leads through the two faces. Conductance g(E) = sum_ij GL_i |G_ij|^2 GR_j with a finite
observation time (imaginary part eta). Lengths in units of a, energies in units of the hopping prefactor.

    python analysis/tight_binding.py '{"eta": 1e-7, "n": 12, "c": [0.005, 0.0075, 0.01], "L": [8, 16, 24, 32], "E": [0, 0.001, 0.003, 0.01, 0.03]}'
    python analysis/tight_binding.py '{"eta": 1e-7, "n": 16, "w": 0.01, "c": [0.0075, 0.02], "L": [8, 16, 24], "E": [0, 0.003, 0.01, 0.03]}'

The output of these runs (w = 0.003, 0.01 and 0.03) is in tight_binding/."""
import sys, json, numpy as np

def sites(L, c, rng):
    A = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]]); D = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / 8
    g = np.stack(np.meshgrid(*[np.arange(L)] * 3, indexing="ij"), -1).reshape(-1, 3)
    p = (g[:, None, None, :] + A[None, :, None, :] + D[None, None, :, :]).reshape(-1, 3)
    p[:, :2] %= L
    p = p[(p[:, 2] > 0) & (p[:, 2] < L)]
    return p[rng.random(len(p)) < c]

def conductance(p, L, E, xi=.41, sign=-1., eta=3e-3, gam0=1., xig=.41, w=0., rng=None):
    d = p[:, None, :] - p[None, :, :]
    d[..., :2] -= L * np.round(d[..., :2] / L)
    r = np.sqrt((d ** 2).sum(-1))
    H = sign * np.exp(-r / xi); np.fill_diagonal(H, w * rng.standard_normal(len(p)) if w else 0)
    gl = gam0 * np.exp(-2 * p[:, 2] / xig); gr = gam0 * np.exp(-2 * (L - p[:, 2]) / xig)
    cols = np.flatnonzero(gr > 1e-9 * gam0)
    out = []
    for e in E:
        M = (e + 1j * eta) * np.eye(len(p)) - H + .5j * np.diag(gl + gr)
        B = np.zeros((len(p), len(cols)), complex); B[cols, np.arange(len(cols))] = 1
        G = np.linalg.solve(M, B)
        out.append(float((gl[:, None] * np.abs(G) ** 2 * gr[cols][None, :]).sum()))
    return np.asarray(out)

if __name__ == "__main__":
    o = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    E = np.asarray(o.get("E", [-.2, -.1, -.05, -.02, -.01, 0, .01, .02, .05, .1, .2])); kw = {k: o[k] for k in ("xi", "sign", "eta", "gam0", "xig", "w") if k in o}
    print("settings", kw, "| energies", E.tolist())
    for c in o.get("c", [.0075, .01, .0125, .015, .02, .025]):
        res = {}
        for L in o.get("L", [8, 12, 16]):
            rng = np.random.default_rng([int(c * 1e5), L, 7])
            g = np.asarray([conductance(sites(L, c, rng), L, E, rng=rng, **kw) for _ in range(o.get("n", 20))])
            res[L] = (np.log(np.clip(g, 1e-300, None)).mean(0), np.log(np.clip(g, 1e-300, None)).std(0, ddof=1) / np.sqrt(len(g)))
        for L in res: print(f"  c {100 * c:4.2f}% L {L:2d}a <ln g>: " + " ".join(f"{m:+6.2f}" for m in res[L][0]))
        Ls = sorted(res); sl = (res[Ls[-1]][0] - res[Ls[0]][0]) / np.log(Ls[-1] / Ls[0]); er = np.hypot(res[Ls[-1]][1], res[Ls[0]][1]) / np.log(Ls[-1] / Ls[0])
        print(f"  c {100 * c:4.2f}% slope        : " + " ".join(f"{m:+6.2f}" for m in sl) + "   (se about " + f"{np.median(er):.2f})")
