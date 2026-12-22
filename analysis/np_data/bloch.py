"""Bands of the voxelised crystal: Yee scheme on one cubic cell (a = n cells) with Bloch boundaries, the same
permittivity points and time step as the production runs. Sources and their fcc translates carry the phase of k, so
only the bands of the primitive fcc cell at k are excited (no folded bands); lines by matrix pencil."""
import sys, time, numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def run(eps, k, steps, rng, project=True, nsrc=6, nprobe=8, every=6):
    """k in units of 2 pi / a. Returns (dt, probe signals (samples, nprobe)) with c = dx = 1."""
    n = eps.shape[0]; dt = .95 / np.sqrt(3); ph = np.exp(2j * np.pi * np.asarray(k, float))
    inv = dt / eps
    E = [np.zeros((n, n, n), complex) for _ in range(3)]; H = [np.zeros((n, n, n), complex) for _ in range(3)]
    def fwd(F, ax):  # F at index + 1 along ax
        G = np.roll(F, -1, ax); s = [slice(None)] * 3; s[ax] = -1; G[tuple(s)] *= ph[ax]; return G
    def bwd(F, ax):  # F at index - 1 along ax
        G = np.roll(F, 1, ax); s = [slice(None)] * 3; s[ax] = 0; G[tuple(s)] *= np.conj(ph[ax]); return G
    h = n // 2; shifts = [(0, 0, 0), (0, h, h), (h, 0, h), (h, h, 0)] if project else [(0, 0, 0)]
    src = []
    for _ in range(nsrc):
        j = int(rng.integers(3)); p = rng.integers(n, size=3); amp = np.exp(2j * np.pi * rng.random())
        for s in shifts:
            q = p + s; wrap = q // n  # translate by s, back into the cell: phase of k for the lattice vector crossed
            src.append((j, tuple(q % n), amp * np.exp(2j * np.pi * np.dot(k, np.asarray(s) / n)) * np.prod(ph ** (-wrap))))
    probes = [(int(rng.integers(3)), tuple(rng.integers(n, size=3))) for _ in range(nprobe)]
    f0, bw = .5 / n, .45 / n; t0 = 4 / bw  # pulse centred on a/lambda 0.5, covering about 0.1-0.9
    out = []
    for it in range(steps):
        H[0] -= dt * ((fwd(E[2], 1) - E[2]) - (fwd(E[1], 2) - E[1]))
        H[1] -= dt * ((fwd(E[0], 2) - E[0]) - (fwd(E[2], 0) - E[2]))
        H[2] -= dt * ((fwd(E[1], 0) - E[1]) - (fwd(E[0], 1) - E[0]))
        E[0] += inv[..., 0] * ((H[2] - bwd(H[2], 1)) - (H[1] - bwd(H[1], 2)))
        E[1] += inv[..., 1] * ((H[0] - bwd(H[0], 2)) - (H[2] - bwd(H[2], 0)))
        E[2] += inv[..., 2] * ((H[1] - bwd(H[1], 0)) - (H[0] - bwd(H[0], 1)))
        t = it * dt
        if t < 2 * t0:
            g = np.exp(-((t - t0) * bw) ** 2) * np.exp(2j * np.pi * f0 * (t - t0))
            for j, p, a in src: E[j][p] += inv[p + (j,)] * a * g
        elif it % every == 0:
            out.append([E[j][p] for j, p in probes])
    return dt * every, np.array(out)

def lines(y, dt, lo, hi, tol=1e-6):
    """Frequencies (cycles per unit time) in [lo, hi] of undamped lines common to the channels of y (samples, ch)."""
    N = len(y); L = N // 3
    Y = np.concatenate([sliding_window_view(y[:, c], L + 1) for c in range(y.shape[1])])
    U, s, Vh = np.linalg.svd(Y, full_matrices=False); M = int((s > tol * s[0]).sum()); V = Vh[:M].T
    z = np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:])
    f, kappa = np.angle(z) / (2 * np.pi * dt), -np.log(abs(z)) / dt
    A = z[None, :] ** np.arange(N)[:, None]; a = np.linalg.lstsq(A, y, rcond=None)[0]; w = np.sqrt((abs(a) ** 2).sum(1))
    ok = (f >= lo) & (f <= hi) & (abs(kappa) < 1e-3 * 2 * np.pi * np.maximum(abs(f), 1e-9)) & (w > 1e-4 * w.max())
    o = np.argsort(f[ok]); return f[ok][o], w[ok][o], kappa[ok][o]

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    eps = np.load(sys.argv[1])["eps"]; n = eps.shape[0]; rng = np.random.default_rng(1)
    # check 1: empty cell, k = (0.3, 0.1, 0): free photon lines |k + G| (a/lambda), with the numerical dispersion of the grid
    k = np.array([.3, .1, 0.]); t = time.time(); dt, y = run(np.ones_like(eps), k, 6000, rng, project=False)
    f, w, _ = lines(y[:, :4], dt, .05 / n, .95 / n); G = np.array([[i, j, l] for i in (-1, 0, 1) for j in (-1, 0, 1) for l in (-1, 0, 1)])
    exact = np.unique(np.round(np.linalg.norm(k + G, axis=1), 6)); exact = exact[exact < .95]
    print("empty cell: found", np.round(f * n, 4)[:12], "\n  |k+G|:  ", exact[:12], f" ({time.time() - t:.0f}s for 6000 steps)")
    # check 2: crystal at X = (1, 0, 0) with and without the fcc projection
    for proj in (True, False):
        t = time.time(); dt, y = run(eps, np.array([1., 0, 0]), 12000, rng, project=proj); f, w, kap = lines(y, dt, .05 / n, .9 / n)
        print(f"crystal at X, projected {proj}: {len(f)} lines:", np.round(f * n, 4)[:24], f"({time.time() - t:.0f}s, {len(y)} samples)")
