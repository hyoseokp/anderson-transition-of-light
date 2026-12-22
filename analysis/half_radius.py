"""Radius of the smallest sphere, centred anywhere in the cube, that holds half (r50) or 90% (r90) of the band intensity, from the 3D records.

    python analysis/half_radius.py OUT.json ROWS.json [ROWS.json ...]

The recorded intensity is convolved with spheres: periodic in x and y, nothing beyond the faces in z. Lengths in lattice constants.
`left` is the energy of the band relative to 1,000 periods. The entries "even" are the same measure for uniform intensity."""
import base64, json, sys, zlib, numpy as np, scipy.fft as sf
from multiprocessing import Pool
A = .5; TIMES = (2000, 5000, 8000, 11000, 14500); BANDS = (("localized", .9905), ("conducting", 1.006))
def spheres(I, h, L, tol=.02):
    ny, nz, nx = I.shape; J = np.zeros((ny, 2 * nz, nx), np.float32); J[:, :nz] = I / I.sum(); F = sf.rfftn(J)
    d = [np.fft.fftfreq(n) * n * s for n, s in zip(J.shape, h)]; r2 = d[0][:, None, None] ** 2 + d[1][None, :, None] ** 2 + d[2][None, None, :] ** 2; out = []
    for share in (.5, .9):
        lo, hi = 0., L
        while hi - lo > tol:
            m = (lo + hi) / 2; best = sf.irfftn(F * sf.rfftn((r2 <= m * m).astype(np.float32)), J.shape)[:, :nz].max(); lo, hi = (lo, m) if best >= share else (m, hi)
        out.append(hi)
    return out
def work(job):
    key, tag, I, h, L = job; return key, tag, spheres(I, h, L)
def jobs(paths):
    for path in paths:
        for r in json.load(open(path, encoding="utf-8"))["rows"]:
            if "volume" not in r: continue
            v = r["volume"]; L = r["L"] / A; t = np.array(v["kept"]); h = [(v[k][1] - v[k][0]) / A for k in ("y_um", "z_um", "x_um")]
            if (r["case"], r["index"]) == FIRST.setdefault(L, (r["case"], r["index"])): yield f"{L:.0f}|even", {}, np.ones(v["shape"], np.float32), h, L
            for name, center in BANDS:
                b = next(q for q in v["bands"] if abs(q["center"] - center) < 1e-6); e = np.frombuffer(zlib.decompress(base64.b64decode(b["env"])), np.uint8).reshape([len(t)] + v["shape"]); ln = lambda T: np.interp(T, v["times"], b["ln_power"])
                for T in TIMES:
                    j = int(np.argmin(abs(t - T))); q = e[j].astype(np.float32); I = np.where(q > 0, 10. ** ((q / 255. - 1) * v["decades"]), 0.)
                    yield f"{L:.0f}|{name}", dict(case=r["case"], index=r["index"], t=float(t[j]), left=float(np.exp(ln(t[j]) - ln(1000)))), I, h, L
FIRST = {}
if __name__ == "__main__":
    out = {}
    with Pool(6) as pool:
        for key, tag, (r50, r90) in pool.imap(work, jobs(sys.argv[2:])): out.setdefault(key, []).append(dict(tag, r50=round(r50, 2), r90=round(r90, 2)))
    json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=0)
    for k, v in out.items():
        for T in sorted({q.get("t", 0) for q in v}):
            s = [q for q in v if q.get("t", 0) == T]; print(k, T, "r50", [q["r50"] for q in s], "r90", [q["r90"] for q in s], "left", [round(q.get("left", 1), 4) for q in s])
