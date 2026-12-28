"""Matrices of the model of coupled vacancy states, from the field of a single vacancy.

    A, S = lcao(pos, rod, L)                      couplings, overlaps and level shifts, real symmetric, sparse
    u, gamma_in, gamma_out = surface(pos, rod, L) drive by the incident wave and losses through the two faces

pos (N, 3): centers of the removed rods in units of a, -L/2 <= x, y < L/2 periodic, |z| < L/2. rod (N): direction 0 to 3 of each rod (SG).
The amplitudes c of the vacancy states solve [A - lam S - 1j diag(gamma_in + gamma_out)] c = -u with lam = lam_of(a/lambda) / lam_of(al0),
and T = k0 cell sum_i gamma_out_i |c_i|^2 / (20 L)^2. The tables are in D10.npz (vacancy) and D15, D20, D25.npz (rods of index 1.5, 2.0, 2.5): r (distance), look (index of a pair),
A2 and S2 (two-center integrals), F (field in the missing rod, for the terms with a third vacancy), shared_ii and shared_ij (cells that
two missing rods share), u, Gamma_left and Gamma_right (by rod direction or depth, in steps of a/8 from the face)."""
import os

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

S0, NA, N2 = .95 / np.sqrt(3), 20, 1 + float(os.environ.get('D_N', 3.6)) ** 2 - float(os.environ.get('D_ND', 1)) ** 2  # Courant number, cells per a, permittivity of the rods
SG = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])  # directions of the rods
lam_of = lambda al: (2 * np.sin(np.pi * S0 * np.asarray(al) / NA) / S0) ** 2  # squared wave number on the grid, per cell^2
al_of = lambda l: 2 * np.arcsin(S0 * np.sqrt(l + 0j) / 2) * NA / (2 * np.pi * S0)  # its inverse, also for complex levels
_C = {}


def tables(path=os.environ.get('D_TAB', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'D10.npz'))):
    if not _C:
        with np.load(path) as z: _C.update({k: z[k] for k in z})
    return _C


def pairs(pos, rod, L, rcut):
    """ordered pairs i -> j closer than rcut (periodic in x and y) and their row in the tables"""
    t = tables(); pos, rod = np.asarray(pos, float), np.asarray(rod, int); P = np.round(pos * NA - 2.5 * SG[rod]).astype(int); assert np.abs(P + 2.5 * SG[rod] - pos * NA).max() < 1e-2 and rcut <= float(t["rmax"]) + 1e-9
    q = pos.copy(); q[:, :2] %= L; q[:, :2][q[:, :2] >= L] = 0; q[:, 2] -= q[:, 2].min(); e = cKDTree(q, boxsize=[L, L, q[:, 2].max() + 2 * rcut + 9]).query_pairs(rcut + 1e-6, output_type="ndarray")
    i, j = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]; d = P[j] - P[i]; d[:, :2] -= NA * L * np.round(d[:, :2] / (NA * L)).astype(int); d = d * SG[rod[i]] // 10; h = t["look"].shape[1] // 2
    r = t["look"][rod[i] ^ rod[j], d[:, 0] + h, d[:, 1] + h, d[:, 2] + h]; assert (r >= 0).all(); return i, j, r


def blocks(w, i, j, n):
    """sparse matrix with the block w[p] (receiver functions, source functions) at (j[p], i[p])"""
    o = np.lexsort((i, j)); return sp.bsr_matrix((w[o], i[o], np.r_[0, np.cumsum(np.bincount(j, minlength=n))]), (n * w.shape[1], n * w.shape[2])).tocsr()


def lcao(pos, rod, L, rcut=4., r3=2.5, Mf=16):
    """fields of the single vacancies as basis: A_ij = <E_i|eps_p + d_j|E_j>, S_ij = <E_i|eps|E_j> with all three-centre terms up to r3"""
    t = tables(); n = len(pos); i, j, r = pairs(pos, rod, L, rcut); c = lambda v: sp.csr_matrix((v, (j, i)), (n, n)); k = t["r"][r] <= r3
    F = blocks(t["F"][r[k]][:, None, :Mf], j[k], i[k], n); X = (N2 - 1) * (F @ F.T); q = t["r"][r] < .36; X = X + sp.csr_matrix((np.full(q.sum(), float(t["shared_ij"])), (j[q], i[q])), (n, n)) + sp.diags(np.bincount(i[q], minlength=n) * float(t["shared_ii"])); near = c(np.ones(len(i))) + sp.identity(n); I = sp.identity(n, format="csr"); return I + c(t["A2"][r]), (I + c(t["S2"][r]) - X.multiply(near)).tocsr()


def surface(pos, rod, L):
    """drive u_i = <E_i|D_i|E_inc> of a plane wave of amplitude 1 at normal incidence, polarised along x, and the leak rates 1/Q through the entrance and the exit face"""
    t = tables(); z, rod = np.asarray(pos)[:, 2], np.asarray(rod, int); d, e = np.round((z + L / 2) * 8).astype(int), np.round((L / 2 - z) * 8).astype(int); n = t["u"].shape[1]; f = lambda a, k: np.where(k < n, a[..., np.minimum(k, n - 1)], 0)
    return np.where(d < n, t["u"][rod, np.minimum(d, n - 1)], 0), f(t["Gamma_left"], d), f(t["Gamma_right"], e)
