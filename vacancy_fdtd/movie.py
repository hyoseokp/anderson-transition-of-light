"""Field against time on a cross-section of a slab lit by a plane wave, or with `beam` (waist in um) by a beam on the axis,
or with `point` by a dipole at a removed rod inside the slab (the cross-section then passes through the dipole).

Sums of Ex, Ey and Ez over a comb of frequencies on the plane y = 0 (from the air before the slab to the air behind
it), weighted by a Gaussian around a centre frequency and transformed back (the convention of vacancy_fdtd.timeres), are the
analytic field there for a pulse of that band. A band is (centre, rms width) in 1/um; its pulse lasts
1 / (2 pi width) periods (rms). Stored per band: log10 of |E|^2 at `times` (8 bits over `DECADES` below its largest
value) and Re Ex at `fast` (8 bits, signed), and for the plane the mask of the solid. Times are periods of a 1 um
wave from the start of the run.
"""
import base64
import math
import time
import zlib

import numpy as np

from .beam import comb
from .io import require
from . import solver, voxels

C = solver.C
DECADES = 8.


def pack(a):
    return base64.b64encode(zlib.compress(np.ascontiguousarray(a).tobytes(), 6)).decode()


def unpack(s, dtype, shape):
    return np.frombuffer(zlib.decompress(base64.b64decode(s)), dtype).reshape(shape)


def vacancies(nodes, edges, a, L, reach=3.):
    """Midpoints of removed rods of a diamond network within `reach` lattice constants of the slab centre and deeper
    than a below the faces, nearest first: pairs of nodes one bond length apart that have lost a rod and are not joined."""
    lone = np.flatnonzero((np.bincount(edges.ravel(), minlength=len(nodes)) < 4) & (np.abs(nodes[:, 2]) < L / 2 - a)
                          & (np.linalg.norm(nodes, axis=1) < reach * a))
    p = nodes[lone]
    d = np.linalg.norm(p[:, None] - p[None], axis=2)
    i, j = np.nonzero(np.triu(np.abs(d - a * math.sqrt(3) / 4) < .02 * a, 1))
    joined = {(int(u), int(v)) for u, v in np.sort(edges[np.isin(edges, lone).all(1)], axis=1)}
    mid = np.array([(p[u] + p[v]) / 2 for u, v in zip(i, j) if tuple(sorted((int(lone[u]), int(lone[v])))) not in joined])
    require(len(mid), "No removed rod near the slab centre")
    return mid[np.argsort(np.linalg.norm(mid, axis=1))]


def frame_times(k):
    """`times`: segments (start, stop, step) of the slow frames; `fast`: (start, stop, step) of the carrier frames."""
    return np.concatenate([np.arange(*s) for s in k["times"]]), np.arange(*k["fast"])


def frames(f, F, bands, t, fast):
    """F: frequencies x points x 3. Per band: log10 |E|^2 (times x points) and Re Ex (fast x points)."""
    out = []
    for center, width in bands:
        keep = np.abs(f - center) <= 4 * width
        g = np.exp(-.5 * ((f[keep] - center) / width) ** 2)
        u = g * np.exp(-2j * math.pi * np.outer(t, f[keep]))
        I = sum(np.abs(u @ F[keep][:, :, j]) ** 2 for j in range(3))
        out.append((np.log10(np.maximum(I, 1e-300)), np.real((g * np.exp(-2j * math.pi * np.outer(fast, f[keep]))) @ F[keep][:, :, 0])))
    return out


def hann(F):
    """The comb sums `F` (lines first, 1 / (2 T) apart for a record of length T) as they would be had the record been
    weighted by sin^2(pi t / T): half of each line less a quarter of the lines two steps to either side. A line is
    then free of the tails of its neighbours (they fall as the cube of the distance instead of the distance). The
    two lines at either end are lost."""
    return .5 * F[2:-2] - .25 * (F[:-4] + F[4:])


def cuts(tf, k, par, W, L, center):
    """Plane monitors through `center` that sum the comb of k["bands"]: one per normal in k["planes"] (default "y")."""
    spec = tf.SpectrumSettings(sampling="custom", apodization="none",
                               custom_frequencies_hz=(comb(k["bands"], par["cycles"]) * C * 1e6).tolist())
    box = dict(x=((0, W, L), (center[0], 0, 0)), y=((W, 0, L), (0, center[1], 0)), z=((W, W, 0), (0, 0, center[2])))
    return [tf.FieldMonitor(id="cut" + n, name="cut" + n, normal=n, size=box[n][0], center=box[n][1], spectrum=spec,
                            record_fields=("Ex", "Ey", "Ez"), record_poynting=(), record_flux=False,
                            downsample=k.get("downsample", 4),
                            time_downsample=max(1, int(.2 * par["ppw"] * math.sqrt(3) / .95))) for n in k.get("planes", "y")]


def record(m, normal, k, W, L, a, center):
    """What one plane of `cuts` saw of a source at `center`, per band of k["bands"]. Distances are from the source,
    to the nearest periodic image in x and y, in units of a; only points inside the slab count.

    Against time (k["times"], periods of a 1 um wave from the start of the run): "ln_power" (ln of the summed
    intensity), "rms" (rms distance), "var" (mean square distance along each of the two in-plane axes) and "ring"
    (ln of the mean intensity in rings of k["ring_step"] a, times x rings). Summed over time: "steady" (the same rings
    for the band-weighted sum over the comb) and "steady_ln" (the mean of ln in each ring). "spectrum" is the
    summed intensity at every comb line of the band ("x" in 1/um). Pictures (log10 over k["decades"] below the
    largest value, 8 bits, v by u) at the times nearest k["keep"] ("env", "top") and at the k["lines"] strongest
    separate lines of the spectrum ("line_x", "line_env", "line_top", with "line_ring" as "steady"). The spectrum,
    the lines and the sum over time are those of the record weighted by sin^2(pi t / run length) (see `hann`)."""
    require(list(m["components"]) == ["Ex", "Ey", "Ez"], "Cut plane components")
    i, j = [q for q in range(3) if q != "xyz".index(normal)]
    pts = np.asarray(m["points_um"], float)
    u, v = np.unique(pts[:, i].round(6)), np.unique(pts[:, j].round(6))
    require(len(u) * len(v) == len(pts), "The cut plane is not a grid")
    grid = np.lexsort((pts[:, i], pts[:, j]))  # rows v, columns u
    order = np.argsort(m["frequency_hz"])
    f = np.asarray(m["frequency_hz"])[order] * 1e-6 / C
    F = np.asarray(m["fields"])[order][:, grid]
    d = [pts[grid, q] - center[q] for q in (i, j)]
    d = [(w - W * np.round(w / W) if q < 2 else w) / a for w, q in zip(d, (i, j))]
    inside = abs(pts[grid, 2]) <= L / 2 + 1e-9
    r = np.hypot(*d)
    step = k.get("ring_step", .5)
    nb = int(W / (2 * a) / step)
    which = np.where(inside & (r < nb * step), np.floor(r / step).astype(int), -1)
    rings = [which == b for b in range(nb)]
    mean = lambda I: np.stack([I[..., b].mean(-1) if b.any() else np.full(I.shape[:-1], np.nan) for b in rings], -1)
    ln = lambda I: np.log(np.maximum(I, 1e-300))
    decades = k.get("decades", DECADES)

    def picture(I):
        lg = np.log10(np.maximum(I, 1e-300))
        top = float(lg[..., inside].max())
        return top, pack(np.round(np.clip((lg - top) / decades + 1, 0, 1) * 255).astype(np.uint8))

    t = np.concatenate([np.arange(*q) for q in k["times"]]).astype(float)
    keep = sorted({int(np.abs(t - v).argmin()) for v in k.get("keep", ())})
    out = []
    for center_x, width in k["bands"]:
        sel = np.abs(f - center_x) <= 4 * width
        g = np.exp(-.5 * ((f[sel] - center_x) / width) ** 2)
        Fb = F[sel]
        amp = (g * np.exp(-2j * math.pi * np.outer(t, f[sel]))).astype(np.complex64)
        I = sum(np.abs((amp @ Fb[:, :, q]).astype(np.complex128)) ** 2 for q in range(3))  # times x points
        tot = np.maximum((I * inside).sum(1), 1e-300)
        Fh, gh, fh = hann(Fb), g[2:-2], f[sel][2:-2]
        lines = sum(np.abs(Fh[:, :, q].astype(np.complex128)) ** 2 for q in range(3))  # comb lines x points
        steady = (gh[:, None] ** 2 * lines).sum(0)
        spectrum = (lines * inside).sum(1)
        peaks = [n for n in np.argsort(spectrum)[::-1] if abs(fh[n] - center_x) <= 2 * width]
        chosen = []
        for n in peaks:  # the strongest lines, at least eight comb steps apart
            if len(chosen) < k.get("lines", 0) and all(abs(n - q) >= 8 for q in chosen):
                chosen.append(int(n))
        band = dict(center=center_x, width=width, x=fh.round(7).tolist(), spectrum=[float(f"{q:.4e}") for q in spectrum],
                    ln_power=ln(tot).round(3).tolist(), rms=np.sqrt((I * inside * r ** 2).sum(1) / tot).round(3).tolist(),
                    var=[((I * inside * w ** 2).sum(1) / tot).round(3).tolist() for w in d],
                    ring=ln(mean(I)).round(2).tolist(), steady=ln(mean(steady)).round(2).tolist(),
                    steady_ln=mean(ln(steady)).round(2).tolist(), line_x=[float(fh[n]) for n in chosen],
                    line_ring=[ln(mean(lines[n])).round(2).tolist() for n in chosen])
        if keep:
            band["top"], band["env"] = picture(I[keep])
        if chosen:
            band["line_top"], band["line_env"] = zip(*(picture(lines[n]) for n in chosen))
        out.append(band)
    return dict(u_um=u.tolist(), v_um=v.tolist(), axes="xyz"[i] + "xyz"[j], r_a=((np.arange(nb) + .5) * step).tolist(),
                times=t.tolist(), kept=[float(t[n]) for n in keep], decades=decades, bands=out)


def stack(tf, k, par, W, L):
    """Planes normal to y, k["pitch"] um apart across the cell and sampled every k["downsample"] cells, that sum the
    comb of k["bands"]: together a coarse volume of the slab. Returns the monitors and their y."""
    spec = tf.SpectrumSettings(sampling="custom", apodization="none",
                               custom_frequencies_hz=(comb(k["bands"], par["cycles"]) * C * 1e6).tolist())
    n = int(round(W / k["pitch"]))
    ys = -W / 2 + (np.arange(n) + .5) * W / n
    return [tf.FieldMonitor(id=f"vol{j:03d}", name=f"vol{j:03d}", normal="y", size=(W, 0, L), center=(0, float(y), 0),
                            spectrum=spec, record_fields=("Ex", "Ey", "Ez"), record_poynting=(), record_flux=False,
                            downsample=k.get("downsample", 8),
                            time_downsample=max(1, int(.2 * par["ppw"] * math.sqrt(3) / .95))) for j, y in enumerate(ys)], ys


def volume(planes, ys, k, W, L, a, center, release=False):
    """What the planes of `stack` saw of a source at `center`, per band of k["bands"]. Against time (k["times"]):
    "ln_power" (ln of the intensity summed over the volume), "rms" (rms distance from the source in three
    dimensions, nearest periodic image in x and y, in a) and "pv" (participation volume (sum I)^2 / sum I^2 in a^3).
    Volumes as pictures (log10 over k["decades"] below the largest value, 8 bits, y by z by x): at the times nearest
    k["keep"] ("env", "top"), summed over time with the band's weight ("steady_env", "steady_top") and at the
    k["lines"] strongest separate comb lines ("line_x", "line_env", "line_top", "line_pv", "line_rms"). The spectrum,
    the lines and the sum over time are those of the record weighted by sin^2(pi t / run length) (see `hann`). With
    k["pictures"] (band numbers) only those bands carry pictures. With `release` every plane's own field array is
    dropped once it is read (m["fields"] becomes None), so that a fine record is held once and not twice."""
    f = F = None
    for n, m in enumerate(planes):
        require(list(m["components"]) == ["Ex", "Ey", "Ez"], "Volume components")
        pts = np.asarray(m["points_um"], float)
        grid = np.lexsort((pts[:, 0], pts[:, 2]))  # rows z, columns x
        order = np.argsort(m["frequency_hz"])
        if F is None:
            f = np.asarray(m["frequency_hz"])[order] * 1e-6 / C
            x, z = np.unique(pts[:, 0].round(6)), np.unique(pts[:, 2].round(6))
            require(len(x) * len(z) == len(pts), "The volume planes are not grids")
            F = np.empty((len(f), len(planes), len(pts), 3), np.complex64)
        F[:, n] = np.asarray(m["fields"])[order][:, grid]
        if release:
            m["fields"] = None
    F = F.reshape(len(f), -1, 3)
    Y, Z, X = np.meshgrid(np.asarray(ys, float), z, x, indexing="ij")
    d = [X - center[0], Y - center[1], Z - center[2]]
    r2 = (sum((w - W * np.round(w / W) if q < 2 else w) ** 2 for q, w in enumerate(d)) / a ** 2).ravel()
    cell = (ys[1] - ys[0]) * (x[1] - x[0]) * (z[1] - z[0]) / a ** 3
    decades = k.get("decades", 5.)
    shape = (len(ys), len(z), len(x))

    def picture(I):
        lg = np.log10(np.maximum(I, 1e-300))
        top = float(lg.max())
        return top, pack(np.round(np.clip((lg - top) / decades + 1, 0, 1) * 255).astype(np.uint8))

    pv = lambda I: (I.sum(-1) ** 2 / np.maximum((I ** 2).sum(-1), 1e-300) * cell)  # I in double precision
    t = np.concatenate([np.arange(*q) for q in k["times"]]).astype(float)
    keep = sorted({int(np.abs(t - v).argmin()) for v in k.get("keep", ())})
    out = []
    for center_x, width in k["bands"]:
        sel = np.flatnonzero(np.abs(f - center_x) <= 4 * width)
        require(len(sel) == sel[-1] - sel[0] + 1, "The comb lines of a band are not neighbours")
        fb, Fb = f[sel[0]:sel[-1] + 1], F[sel[0]:sel[-1] + 1]  # a view: the record is not copied per band
        g = np.exp(-.5 * ((fb - center_x) / width) ** 2)
        amp = (g * np.exp(-2j * math.pi * np.outer(t, fb))).astype(np.complex64)
        I = sum(np.abs((amp @ Fb[:, :, q]).astype(np.complex128)) ** 2 for q in range(3))  # times x voxels
        tot = np.maximum(I.sum(1), 1e-300)
        gh, fh = g[2:-2], fb[2:-2]
        # intensity of the weighted comb lines n .. m - 1 at every voxel, a few lines at a time
        some = lambda n, m: sum(np.abs(hann(Fb[n:m + 4])[:, :, q].astype(np.complex128)) ** 2 for q in range(3))
        spectrum, steady = np.empty(len(fh)), 0.
        for n in range(0, len(fh), 8):
            part = some(n, min(n + 8, len(fh)))
            spectrum[n:n + len(part)] = part.sum(1)
            steady = steady + gh[n:n + len(part)] ** 2 @ part
        lines = {}
        chosen = []
        for n in np.argsort(spectrum)[::-1]:  # the strongest lines, at least eight comb steps apart
            if abs(fh[n] - center_x) <= 2 * width and len(chosen) < k.get("lines", 0) and all(abs(n - q) >= 8 for q in chosen):
                chosen.append(int(n))
                lines[int(n)] = some(n, n + 1)[0]
        band = dict(center=center_x, width=width, x=fh.round(7).tolist(), spectrum=[float(f"{q:.4e}") for q in spectrum],
                    ln_power=np.log(tot).round(3).tolist(), rms=np.sqrt((I * r2).sum(1) / tot).round(3).tolist(),
                    pv=pv(I).round(1).tolist(), line_x=[float(fh[n]) for n in chosen],
                    line_pv=[float(pv(lines[n])) for n in chosen], line_rms=[float(np.sqrt((lines[n] * r2).sum() / lines[n].sum())) for n in chosen])
        if len(out) in k.get("pictures", range(len(k["bands"]))):
            band["steady_top"], band["steady_env"] = picture(steady)
            if keep:
                band["top"], band["env"] = picture(I[keep])
            if chosen:
                band["line_top"], band["line_env"] = zip(*(picture(lines[n]) for n in chosen))
        out.append(band)
    return dict(y_um=np.asarray(ys, float).tolist(), z_um=z.tolist(), x_um=x.tolist(), shape=list(shape), times=t.tolist(),
                kept=[float(t[n]) for n in keep], decades=decades, voxel_a3=float(cell), bands=out)


def solve(c, design, job):
    """One plane-wave run in the sample of `job`. Returns the row for the output file."""
    import torch
    import torchfdtd as tf
    from torchfdtd.solver import field_axes
    k = design["dipole"]["movie"]
    if c["device"] == "cuda":
        require(torch.cuda.is_available(), "CUDA unavailable")
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    base = solver.project(tf, c, job, design)
    par = solver.parameters(c, job)
    require(list(base.region.shape) == par["shape"], "The grid does not have the expected shape.")
    L, W = job["L"], job.get("W", job["L"])
    spec = tf.SpectrumSettings(sampling="custom", apodization="none",
                               custom_frequencies_hz=(comb(k["bands"], par["cycles"]) * C * 1e6).tolist())
    at0, comp = None, "Ex"
    if k.get("point") and k.get("site"):  # the dipole of vacancy_fdtd.dipole: same rod, shift and component
        from .dipole import place
        comp, _, at0, _ = place(None, base.region, job, k, design)
        at0 = list(at0)
    elif k.get("point"):  # the dipole: the removed rod number job["index"] from the slab centre
        nodes, edges, _ = voxels.network(design, job)
        at0 = [float(v) for v in vacancies(nodes, edges, design["a"], L)[job["index"]]]
    plane = tf.FieldMonitor(id="cut", name="cut", normal="y", size=(W, 0, L + 2 * k.get("margin", .8)), center=(0, at0[1] if at0 else 0, 0),
                            spectrum=spec, record_fields=("Ex", "Ey", "Ez"), record_poynting=(), record_flux=False,
                            downsample=k.get("downsample", 2),
                            time_downsample=max(1, int(.2 * par["ppw"] * math.sqrt(3) / .95)))
    sources = base.sources
    if k.get("beam"):  # a beam on the axis: nested square patches of the plane source; amplitudes step along exp(-x^2 / waist^2)
        n = k["beam"].get("steps", 8)
        sources = [base.sources[0].model_copy(update=dict(id=f"beam{i}", name=f"beam{i}", amplitude=1 / n, size=(float(s), float(s), 0)))
                   for i, s in enumerate(2 * k["beam"]["waist"] * np.sqrt(-np.log((np.arange(n) + .5) / n)))]
    if at0:
        sources = [base.sources[0].model_copy(update=dict(id="dipole", name="dipole", kind="point", component=comp, center=tuple(at0), size=(0, 0, 0)))]
    p = tf.Project.model_validate(base.model_copy(update=dict(
        materials=[m for m in base.materials if m.name == "air"], sources=sources, monitors=[plane])).model_dump())
    eps, fill, sha = voxels.grid(base.region, design, job, c)
    res, alerts = solver.forward(tf, p, eps)
    m = res.field_monitor("cut")
    require(list(m["components"]) == ["Ex", "Ey", "Ez"], "Cut plane components")
    pts = np.asarray(m["points_um"], float)
    x, z = np.unique(pts[:, 0].round(6)), np.unique(pts[:, 2].round(6))
    require(len(x) * len(z) == len(pts), "The cut plane is not a grid")
    grid = np.lexsort((pts[:, 0], pts[:, 2]))  # rows z, columns x
    ax = [np.asarray(v, float) for v in field_axes(base.region, "Ex")]
    at = [np.abs(a[:, None] - v[None]).argmin(0) for a, v in ((ax[0], x), (ax[2], z))]
    iy = int(np.abs(ax[1] - (at0[1] if at0 else 0)).argmin())
    solid = (eps[at[0]][:, iy][:, at[1]][..., 0] > (1 + design["n"] ** 2) / 2).T  # z by x
    solid = (solid.cpu().numpy() if hasattr(solid, "cpu") else np.asarray(solid)).astype(np.uint8)
    del eps
    order = np.argsort(m["frequency_hz"])
    t, fast = frame_times(k)
    decades = k.get("decades", DECADES)
    bands = []
    for (center, width), (lg, re) in zip(k["bands"], frames(np.asarray(m["frequency_hz"])[order] * 1e-6 / C,
                                                            np.asarray(m["fields"])[order][:, grid], k["bands"], t, fast)):
        top, peak = float(lg.max()), float(np.abs(re).max())
        bands.append(dict(center=center, width=width, top=top, peak=peak,
                          env=pack(np.round(np.clip((lg - top) / decades + 1, 0, 1) * 255).astype(np.uint8)),
                          real=pack(np.round(re / max(peak, 1e-300) * 127).astype(np.int8))))
    return dict(kind="movie", source=at0, component=comp, x_um=x.tolist(), z_um=z.tolist(), times=t.tolist(), fast=fast.tolist(), decades=decades,
                solid=pack(solid), movie=bands, fill=fill, project_sha=sha, warnings=alerts,
                late_growth=solver.late_growth(res), seconds=time.perf_counter() - start,
                updates=par["cells"] * par["steps"], device=c["device"], precision=c["precision"],
                peak_bytes=int(torch.cuda.max_memory_allocated()) if c["device"] == "cuda" else 0)
