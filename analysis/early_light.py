"""Distance from the source that holds half of the light in the first optical periods (first pictures of Fig. 4(a)).

    python analysis/early_light.py ROWS.json [PERIODS ...]        (ROWS.json: the record of the run early125)

For each band: the width, the r.m.s. duration of the field of a pulse with this width, and at the given times the radius of
the sphere around the source that holds half of the light, with the energy in the cube relative to its maximum. Lengths in
lattice constants, periodic distances in x and y."""
import base64, json, sys, zlib, numpy as np

A, F0 = .5, 1.006  # um per lattice constant, vacancy level in 1/um
r = json.load(open(sys.argv[1], encoding="utf-8"))["rows"][0]; v = r["volume"]; t = np.array(v["kept"]); times = [float(q) for q in sys.argv[2:]] or [20, 300]
y, z, x = np.meshgrid(*(np.array(v[k]) / A for k in ("y_um", "z_um", "x_um")), indexing="ij"); p, W = np.array(r["position"]) / A, r["W"] / A
d = [x - p[0], y - p[1], z - p[2]]
for q in d[:2]:
    q -= W * np.round(q / W)
s = np.sqrt(sum(q ** 2 for q in d)).ravel(); o = np.argsort(s)
for b in v["bands"][:2]:
    e = np.frombuffer(zlib.decompress(base64.b64decode(b["env"])), np.uint8).reshape(len(t), -1).astype(float)
    I = np.where(e > 0, 10. ** ((e / 255. - 1) * v["decades"]), 0.)
    print(f"a/lambda = {b['center'] * A:.4f}: r.m.s. width {b['width'] * A:.5f} in a/lambda ({100 * b['width'] / F0:.1f}%), field of a pulse {1 / (2 * np.pi * b['width']):.0f} periods r.m.s.")
    for T in times:
        j = int(np.argmin(abs(t - T))); w = np.cumsum(I[j][o]); ln = np.interp(t[j], v["times"], b["ln_power"])
        print(f"   {t[j]:.0f} periods: half of the light within {s[o][np.searchsorted(w, w[-1] / 2)]:.1f}a of the source, energy {100 * np.exp(ln - max(b['ln_power'])):.0f}% of its maximum")
