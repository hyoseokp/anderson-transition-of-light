"""One vacancy: its level, and its intensity against the distance (Fig. 1(b) and the table of the single vacancy).

    python analysis/vacancy_profile.py ROWS.json OUT.json        (ROWS.json: rows of the runs with one removed rod)

The intensity |E|^2 on the plane through the source is recorded in Gaussian frequency bands. `level`: a/lambda of the
state, from the ratio of the energies in the two strongest bands in the last stored frame, 880 periods after
the pulse. `I`: intensity of the
strongest band at that time, averaged over rings of 0.2a around the source. `xi`: decay length of the amplitude, -2 divided
by the slope of ln I over all rings beyond 0.5a (the value in the paper). `slope`, `intercept`: the same line for the rings
between 0.5a and 2.6a that lie 30 times above the floor of the record. Lengths in lattice constants."""
import base64, json, sys, zlib, numpy as np

un = lambda s, sh: np.frombuffer(zlib.decompress(base64.b64decode(s)), np.uint8).reshape(sh)
a = .5; out = {}
for row in json.load(open(sys.argv[1], encoding="utf-8"))["rows"]:
    x, z, t, D, L = np.asarray(row["x_um"]) / a, np.asarray(row["z_um"]) / a, np.asarray(row["times"]), row["decades"], row["L"] / a
    xs, ys, zs = np.asarray(row["source"]) / a
    inside = np.abs(z) <= L / 2
    r = np.sqrt((x[None] - xs) ** 2 + (z[inside, None] - zs) ** 2)
    j = len(t) - 1; bands = []
    for b in row["movie"]:
        low = 10 ** (b["top"] - D)
        I = 10 ** (un(b["env"], (len(t), len(z), len(x))).astype(np.float32) / 255 * D - D + b["top"]) - np.float32(low)
        bands.append((I[j][inside].sum(), b["center"], b["width"], I[j][inside].astype(np.float64), low))
    bands.sort(key=lambda q: -q[0]); (p1, c1, w, I, low), (p2, c2) = bands[0], bands[1][:2]
    level = ((c1 + c2) / 2 + w ** 2 * np.log(p2 / p1) / (2 * (c2 - c1))) * a
    edges = np.arange(0, 3.01, .2); mid = (edges[:-1] + edges[1:]) / 2
    prof = np.asarray([I[(r >= lo) & (r < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])]); prof /= prof[0]
    ok = (mid > .5) & (mid < 2.6) & (prof > 30 * low / I.max())
    k = np.polyfit(mid[ok], np.log(prof[ok]), 1); far = (mid >= .5) & (prof > 0); xi = -2 / np.polyfit(mid[far], np.log(prof[far]), 1)[0]
    out[row["case"]] = dict(band=c1 * a, r=mid.tolist(), I=prof.tolist(), slope=float(k[0]), intercept=float(k[1]), dx=float(x[1] - x[0]), plane_y=float(ys), level=round(float(level), 5), xi=round(float(xi), 4))
    print(row["case"], f"level a/lambda = {level:.4f}, decay length of the amplitude {xi:.2f}a, rods fill {row['fill']:.3f}")
json.dump(out, open(sys.argv[2], "w"), indent=1)
