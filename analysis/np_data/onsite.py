"""Energy of narrow frequency bands at the source against time (Supplemental Material, energy at the source).

    python analysis/np_data/onsite.py ROWS.json OUT.json [BANDS]

ROWS.json: rows of mode2a (c = 2%) or mode2b (c = 1%), which hold the field at the source. BANDS: centres in 1/um, comma
separated. Each band is a Gaussian of r.m.s. width 0.0007 / um. Stored per band: the time in periods, the mean over the
sources of the logarithm of the energy, the same for each source (every tenth value), and the time in which the energy of
each source falls by a factor e, from a line fitted between 3,000 periods and 1,500 periods before the end."""
import base64, json, sys, numpy as np

rows = json.load(open(sys.argv[1], encoding="utf-8"))["rows"]
bands = [float(v) for v in (sys.argv[3] if len(sys.argv) > 3 else ".9905,.994,.997,1.006,1.015,1.018,1.0215").split(",")]


def trace(q):
    t = q["trace"]; z = np.frombuffer(base64.b64decode(t["data"]), np.complex64).astype(np.complex128)
    return t["first"] + t["step"] * np.arange(len(z)), z, t


def band(tau, z, x0, xc, w=.0007):
    """Complex envelope of the band (Gaussian of width w around xc), by a Gaussian average in time."""
    st = 1 / (2 * np.pi * w); dt = tau[1] - tau[0]; n = int(4 * st / dt)
    k = np.exp(-.5 * (np.arange(-n, n + 1) * dt / st) ** 2); k /= k.sum()
    return np.convolve(z * np.exp(-2j * np.pi * (xc - x0) * tau), k, mode="same")


out = {}
for xc in bands:
    taus, curves = [], []
    for q in rows:
        tau, z, t = trace(q)
        e = np.abs(band(tau, z, t["x0"], xc)) ** 2
        late = (tau >= 3000) & (tau <= tau[-1] - 1500)
        s = np.polyfit(tau[late], np.log(e[late]), 1)[0]
        taus.append(-1 / s if s < 0 else np.inf); curves.append(np.log(e))
    m = np.mean(curves, 0)
    out[str(xc)] = dict(tau=tau[::10].round(0).tolist(), mean_ln=m[::10].round(3).tolist(), each=[c[::10].round(3).tolist() for c in curves], efold=[float(min(v, 1e9)) for v in taus])
    print(f"a/lambda = {xc / 2:.5f}: e-fold times {[int(min(v, 999999)) for v in taus]}")
json.dump(out, open(sys.argv[2], "w"))
