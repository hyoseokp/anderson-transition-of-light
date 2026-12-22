"""Two localized modes that exchange energy: tools for the 3D dipole records (volume of a band against time, maps
of single spectral lines). Times in periods of 1 um (the unit of the records), frequencies as a/lambda."""
import base64, json, zlib, numpy as np

def load(path):
    rows = json.load(open(path, encoding="utf-8")); return rows["rows"] if isinstance(rows, dict) else rows

def unpack(s, shape, decades):
    """Intensity relative to the largest stored value; values at the floor of the 8-bit scale become 0."""
    u = np.frombuffer(zlib.decompress(base64.b64decode(s)), np.uint8).reshape(shape).astype(float)
    return np.where(u > 0, 10 ** ((u / 255 - 1) * decades), 0.)

def frames(row, band):
    """(times, I[t, y, z, x] in absolute units of the record, total from the record's own ln_power)."""
    v = row["volume"]; b = v["bands"][band]; kept = np.array(v["kept"]); t = np.array(v["times"])
    I = unpack(b["env"], [len(kept)] + v["shape"], v["decades"]); I *= 10 ** b["top"]
    tot = np.exp(np.array(b["ln_power"]))[[int(abs(t - q).argmin()) for q in kept]]
    return kept, I, tot

def lines(row, band, floor=.02, gap=3, weighted=True):
    """Separate peaks of the volume-summed fine spectrum: (a/lambda, strength relative to the strongest), by a
    parabola through ln of the three comb values at each local maximum."""
    b = row["volume"]["bands"][band]; x, s = .5 * np.array(b["x"]), np.array(b["spectrum"]); out = []
    if weighted: s = s * np.exp(-((2 * x - b["center"]) / b["width"]) ** 2)  # as the frames of the band see the lines
    for i in range(1, len(s) - 1):
        if s[i] >= s[i - 1] and s[i] > s[i + 1] and s[i] > floor * s.max() and s[i] == s[max(0, i - gap):i + gap + 1].max():
            l = np.log(s[i - 1:i + 2]); d = .5 * (l[0] - l[2]) / (l[0] - 2 * l[1] + l[2]); out.append((x[i] + d * (x[1] - x[0]), float(np.exp(l[1] - .25 * (l[0] - l[2]) * d))))
    out.sort(key=lambda q: -q[1]); top = out[0][1] if out else 1.
    return [(f, w / top) for f, w in out]

def oscillation(t, I, period, t0=2000.):
    """Least squares at every voxel of the share I / sum(I) after t0: mean + C cos + S sin at the given period.
    Returns (mean share, complex amplitude C - iS of the oscillating share, times used, shares used)."""
    m = t >= t0; tt = t[m]; P = I[m] / I[m].sum((1, 2, 3), keepdims=True); w = 2 * np.pi / period
    A = np.stack([np.ones_like(tt), np.cos(w * tt), np.sin(w * tt)], 1); coef = np.linalg.pinv(A) @ P.reshape(len(tt), -1)
    return coef[0].reshape(I.shape[1:]), (coef[1] - 1j * coef[2]).reshape(I.shape[1:]), tt, P

def best_period(t, I, guess, t0=2000., span=.25, n=201):
    """Period near `guess` at which the oscillating part of the shares is largest (sum over voxels of |amplitude|^2)."""
    ps = guess * np.linspace(1 - span, 1 + span, n); val = [float((abs(oscillation(t, I, p, t0)[1]) ** 2).sum()) for p in ps]
    return float(ps[int(np.argmax(val))]), ps, np.array(val)

def sites(row, mean, osc):
    """Split the volume in the two sets of voxels that oscillate in antiphase. Returns (mask A, mask B, phase
    reference, centroids of the oscillating share in a, separation in a through the periodic x and y)."""
    v = row["volume"]; a = row.get("a", .5); ref = np.angle((osc ** 2).sum()) / 2  # axis of the oscillation in the complex plane
    proj = (osc * np.exp(-1j * ref)).real; A, B = proj > 0, proj < 0
    y, z, x = (np.array(v[k]) / a for k in ("y_um", "z_um", "x_um")); Y, Z, X = np.meshgrid(y, z, x, indexing="ij"); W = row["W"] / a  # lateral period in a
    def centroid(mask):
        wgt = np.where(mask, abs(proj), 0); out = []
        for q, per in ((X, W), (Y, W), (Z, None)):
            if per: ang = 2 * np.pi * q / per; out.append(float(np.angle((wgt * np.exp(1j * ang)).sum()) * per / (2 * np.pi)))
            else: out.append(float((wgt * q).sum() / wgt.sum()))
        return np.array(out)
    ca, cb = centroid(A), centroid(B); d = ca - cb; d[:2] -= W * np.round(d[:2] / W)
    if np.where(A, mean, 0).sum() < np.where(B, mean, 0).sum(): A, B, ca, cb = B, A, cb, ca  # A holds more of the mean energy
    return A, B, ref, ca, cb, float(np.linalg.norm(d))

def line_maps(row, band):
    """[(a/lambda, intensity map normalised to sum 1)] of the separate lines the record kept for this band."""
    v = row["volume"]; b = v["bands"][band]
    out = []
    for x, env in zip(b.get("line_x", []), b.get("line_env", [])):
        I = unpack(env, v["shape"], v["decades"]); out.append((.5 * x, I / I.sum()))
    return out

def radius(row, w):
    """rms distance (a) of the weight w from its own centroid, through the periodic x and y."""
    v = row["volume"]; a = row.get("a", .5); W = row["W"] / a; y, z, x = (np.array(v[k]) / a for k in ("y_um", "z_um", "x_um")); Y, Z, X = np.meshgrid(y, z, x, indexing="ij")
    c = [float(np.angle((w * np.exp(2j * np.pi * q / W)).sum()) * W / (2 * np.pi)) for q in (X, Y)] + [float((w * Z).sum() / w.sum())]
    d = [X - c[0], Y - c[1], Z - c[2]]; d[0] -= W * np.round(d[0] / W); d[1] -= W * np.round(d[1] / W)
    return np.array(c), float(np.sqrt((w * (d[0] ** 2 + d[1] ** 2 + d[2] ** 2)).sum() / w.sum()))
