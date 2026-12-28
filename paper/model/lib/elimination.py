"""Solution of [lam S - A + 1j diag(gamma_in + gamma_out)] psi = U by block elimination along z; every column of U keeps its own scale.
prep(): layers of the matrices, plain numpy. Sys: the arrays on the CPU or, with gpu=True, on the GPU (CuPy).
Sys.col(lam): ln sum_j gamma_out_j |psi_jn|^2 for every column n."""
import numpy as np, scipy.sparse as sp
try:
    import cupy as cp, cupyx.scipy.sparse as csp
    from cupyx.lapack import gesv
    from cupyx.scipy.linalg import lu_factor, solve_triangular
except Exception: cp = csp = None


def prep(A, S, z, gl, gr, U, layer=2., tol=1e-7):
    """sites are sorted by z here; returns a dict of index lists per layer. gl, gr: Gamma of build()"""
    N = len(z); o = np.argsort(z, kind="stable"); z, gl, gr = z[o], np.asarray(gl)[o], np.asarray(gr)[o]
    C = (sp.csr_matrix(A) + 1j * sp.csr_matrix(S))[o][:, o]; C = sp.triu(C, format="csr"); C.sort_indices(); assert (C.indices[C.indptr[:-1]] == np.arange(N)).all()
    out = int(np.argmax(gr > tol * gr.max())); b = np.unique(np.r_[0, np.searchsorted(z, np.arange(z[0] + layer, z[out] + 1e-9, layer)), out]); b = b[b <= out]
    if len(b) > 2 and b[-1] - b[-2] < .3 * (b[1] - b[0]): b = np.delete(b, -2)
    b = np.r_[b, N] if b[-1] < N else b; last = np.maximum.accumulate(C.indices[C.indptr[1:] - 1]) + 1; K = len(b) - 1
    e = [b[1]] + [max(last[b[k + 1] - 1], b[min(k + 2, K)]) for k in range(K)]; row = np.repeat(np.arange(N), np.diff(C.indptr)); st = []
    for k in range(K):
        q = slice(C.indptr[b[k]], C.indptr[b[k + 1]]); r, c, v = row[q] - b[k], C.indices[q] - b[k], C.data[q]; m, na, nb = int(b[k + 1] - b[k]), int(e[k] - b[k + 1]), int(e[k + 1] - e[k])
        i1, i2, i3 = c < m, (c >= m) & (c < m + na), c >= m + na; T = None
        if nb: T = sp.csr_matrix((np.arange(1, i3.sum() + 1, dtype=float), (c[i3] - m - na, r[i3])), shape=(nb, m)); w = v[i3][T.data.astype(int) - 1]; T = (w.real, w.imag, T.indices.astype(np.int32), T.indptr.astype(np.int32), np.repeat(np.arange(nb), np.diff(T.indptr)).astype(np.int32))
        f = lambda i, n, dc: (r[i].astype(np.int64) * n + c[i] - dc, v[i].real, v[i].imag); q = i1 & (r != c); st.append((m, na, nb, f(i1, m, 0), (c[q].astype(np.int64) * m + r[q], *f(q, m, 0)[1:]), f(i2, na, m), T))
    U = np.asarray(U)[o].reshape(N, -1); n = int(np.flatnonzero(np.abs(U).max(1) > 0).max()) + 1
    return dict(st=st, b=b, e=e, gam=gl + gr, gr=gr[b[K - 1]:], N=N, K=K, U=U[:n], front=int(max([e[k + 1] - b[k + 1] for k in range(K - 1)] + [b[1]])))


class Sys:
    def __init__(s, p, gpu=True, dtype=None, inv=0):
        xp = s.xp = cp if gpu else np; s.gpu = gpu; s.ct = np.dtype(dtype or ("c8" if gpu else "c16")); s.rt = np.dtype("f4" if s.ct == "c8" else "f8"); s.inv = inv
        up = lambda a: xp.asarray(a, "f8") if a.dtype.kind == "f" else xp.asarray(a)          # matrix elements in double: lam S - A is formed before rounding, else the frequency itself is rounded by 3e-8
        s.st = [(m, na, nb, tuple(map(up, a)), tuple(map(up, h)), tuple(map(up, q)), tuple(map(up, T)) if T is not None else None) for m, na, nb, a, h, q, T in p["st"]]
        s.b, s.e, s.N, s.K, s.front = p["b"], p["e"], p["N"], p["K"], p["front"]; s.gam, s.gr, s.U = xp.asarray(p["gam"], s.rt), xp.asarray(p["gr"], s.rt), xp.asarray(p["U"], s.ct)
    def _u(s, i, j):
        n = len(s.U)
        if j <= n: return s.U[i:j]
        X = s.xp.zeros((j - i, s.U.shape[1]), s.ct); X[:max(n - i, 0)] = s.U[i:n] if n > i else 0; return X
    def flops(s): nx = s.U.shape[1]; return float(sum(8 / 3 * m ** 3 + 8. * m * m * (na + nb + nx) + 8. * m * na * (na + nb + nx) for m, na, nb, *_ in s.st))
    def _solve(s, D, R):
        if not s.gpu: return np.linalg.solve(D, R)
        m = len(D); nb = s.inv
        if not nb or m <= 2 * nb: D = cp.asfortranarray(D); gesv(D, R); return R
        lu, piv = lu_factor(cp.asfortranarray(D), overwrite_a=True, check_finite=False); pv = cp.asnumpy(piv); p = np.arange(m)                                     # LU with partial pivoting, then blocked substitution with products only
        for i, k in enumerate(pv):
            if k != i: p[i], p[k] = p[k], p[i]
        R = R[cp.asarray(p)]; q = list(range(0, m, nb)); I = cp.eye(nb, dtype=s.ct, order="F")
        for i in q:
            j = min(i + nb, m); R[i:j] = solve_triangular(lu[i:j, i:j], I[:j - i, :j - i], lower=True, unit_diagonal=True, check_finite=False) @ R[i:j]
            if j < m: R[j:] -= lu[j:, i:j] @ R[i:j]
        for i in q[::-1]:
            j = min(i + nb, m); R[i:j] = solve_triangular(lu[i:j, i:j], I[:j - i, :j - i], lower=False, check_finite=False) @ R[i:j]
            if i: R[:i] -= lu[:i, i:j] @ R[i:j]
        return R
    def col(s, lam):
        xp, ct = s.xp, s.ct; F = xp.zeros((int(s.b[1]),) * 2, ct); X = s._u(0, int(s.b[1])).copy(); lg = 0.; sparse = csp.csr_matrix if s.gpu else sp.csr_matrix; tiny = np.float32(1e-30)
        for k, (m, na, nb, (i1, a1, s1), (j1, b1, t1), (i2, a2, s2), T) in enumerate(s.st):
            D = F[:m, :m].copy(); D.ravel()[i1] += (lam * s1 - a1).astype(ct); D.ravel()[j1] += (lam * t1 - b1).astype(ct); i = xp.arange(m); D[i, i] += 1j * s.gam[int(s.b[k]):int(s.b[k + 1])]
            if k == s.K - 1:
                P = xp.linalg.solve(D, X); r = xp.log((s.gr.astype("f8")[:, None] * xp.abs(P).astype("f8") ** 2).sum(0)) + 2 * lg; return xp.asnumpy(r) if s.gpu else np.asarray(r)
            C = F[m:, :m].T.copy(); nx = X.shape[1]; R = xp.zeros((m, na + nb + nx), ct, order="F")
            if na: v = (lam * s2 - a2).astype(ct); B = F[:m, m:].copy(); B.ravel()[i2] += v; C.ravel()[i2] += v; R[:, :na] = B; del B
            if nb: Q = sparse(((lam * T[1] - T[0]).astype(ct), T[2], T[3]), shape=(nb, m)); Q.has_canonical_format = True; R[T[2], na + T[4]] = Q.data
            R[:, na + nb:] = X[:m]; R = s._solve(D, R); Z, Y = R[:, :na + nb], R[:, na + nb:]; G = xp.empty((na + nb,) * 2, ct); Xn = xp.empty((na + nb, nx), ct)
            if na: W = C.T @ Z; W[:, :na] -= F[m:, m:]; G[:na] = -W; Xn[:na] = X[m:] - C.T @ Y; del W
            if nb: G[na:] = -(Q @ Z); Xn[na:] = s._u(int(s.e[k]), int(s.e[k + 1])) - Q @ Y
            F = G; f = xp.maximum(xp.abs(Xn).max(0), tiny); lg = lg + xp.log(f.astype("f8")); X = Xn / f.astype(s.rt)
