"""Internal point dipole in a slab: local density of states, energy check, dwell time and field decay.

A soft point source adds s_n to one E value each step, which is the current J = -eps s / dt in that cell. The work it
does on the field in step n is eps s_n (E_n + E_{n+1}) / 2, exact for the leapfrog energy. Its spectrum
eps Re[S* M] (M: transform of the mid-step field) is the emitted power, and Re[S* M] / (eps |S|^2) is the local
density of states per unit current. Divided by the same quantity in an empty box open on all sides it is the density
of states relative to vacuum: near zero in a gap, smooth in a transport band, sharp lines that change from place to
place where states are localized. The flux through the two open faces has to return the work (`leak`: 1 when all the
energy has left, less while a mode still rings), the trace at the source after the pulse gives the dwell time, and a
field plane through the dipole gives the decay of intensity with distance.
"""
import base64
import math
import time

import numpy as np

from .io import require
from . import solver, voxels

C = solver.C
BOX = 1.5  # micrometres: open interior of the vacuum box
_VACUUM = {}


def dtft(y, t, f, chunk=20000):
    """sum_n y_n exp(2 pi i f t_n) for every f."""
    out = np.zeros(len(f), complex)
    for i in range(0, len(y), chunk):
        out += np.exp(2j * np.pi * np.outer(f, t[i:i + chunk])) @ y[i:i + chunk]
    return out


def pulse_end(s):
    """Index of the first step after the source pulse."""
    return min(len(s) - 1, int(np.flatnonzero(abs(s) > 1e-6 * abs(s).max())[-1]) + 1)


def work(s, trace, t, f, taper):
    """(Re[S* M], |S|^2) at frequencies f. `trace` is the field at the source after each step.

    The charge a pulse with a small mean leaves behind holds a static field; it follows the running sum of s and is
    removed, since cut off at the end of the run it would leak into every frequency. With `taper`, a triangular
    window from the end of the pulse to the end of the run keeps the spectrum of an unfinished ring-down
    non-negative."""
    charge = np.cumsum(s)
    if abs(charge[-1]) > 0:
        trace = trace - trace[-max(1, len(trace) // 10):].mean() * charge / charge[-1]
    mid = (trace + np.concatenate([[0.], trace[:-1]])) / 2
    if taper:
        mid = mid * np.minimum(1., (t[-1] - t) / (t[-1] - t[pulse_end(s)]))
    S = dtft(s, t, f)
    return (np.conj(S) * dtft(mid, t, f)).real, abs(S) ** 2


def samples(p):
    """(cell index, increments s_n) of the one point source of project p."""
    from torchfdtd.injection import source_terms
    (_, loc, s, profile), = source_terms(p, p.sources[0])
    require(profile is None, "A point source has no profile")
    return tuple(int(v) for v in loc), np.asarray(s, float)


def flux(result, name, f):
    m = result.field_monitor(name)
    order = np.argsort(m["frequency_hz"])
    require(np.allclose(np.asarray(m["frequency_hz"])[order], f, rtol=1e-10, atol=0), "Monitor frequencies")
    return np.asarray(m["flux"], float)[order]


def vacuum(tf, c):
    """The empty box, open on all six sides, with the grid step and pulse of c: `ldos` = Re[S* M] / |S|^2 and
    `flux_per_work`, the flux through a closed box of planes over the work (the factor between the two units)."""
    key = repr(sorted((k, repr(v)) for k, v in c.items() if k not in ("cycles", "timeres")))
    if key not in _VACUUM:
        m, pml = c["ppw"], c["pml"]
        f = solver.frequency_axis(c) * C * 1e6
        spec = tf.SpectrumSettings(sampling="custom", apodization="none", custom_frequencies_hz=f.tolist())
        side = BOX + 2 * pml / m
        faces = {a + "_" + s: tf.BoundaryFace(kind="pml", **c.get("z_pml", {})) for a in "xyz" for s in ("min", "max")}
        steps = math.ceil(c.get("reference_cycles", 100) * m * math.sqrt(3) / .95)
        region = tf.Region(dimension="3d", size=(side,) * 3, mesh=1 / m, steps=steps, backend=c["device"],
                           precision=c["precision"], material_sampling="yee", courant_factor=.95, pml_cells=pml,
                           boundaries=tf.Boundaries(**faces), memory_mode="resident", execution_mode="resident",
                           cuda_kernel="fused" if c["device"] == "cuda" else "torch", snapshot_interval=min(10000, steps))
        h = BOX / 3
        planes = [tf.FieldMonitor(id=a + s, name=a + s, normal=a, center=tuple(g * h * (b == a) for b in "xyz"),
                                  size=tuple(0 if b == a else 2 * h for b in "xyz"), spectrum=spec,
                                  record_fields=(), record_poynting=())
                  for a in "xyz" for s, g in (("-", -1), ("+", 1))]
        p = tf.Project(name="Vacuum dipole", region=region, materials=[tf.Material(name="air", index=1.)],
                       sources=[tf.Source(id="dipole", kind="point", component="Ex", center=(0, 0, 0),
                                          **{"wavelength": 1., "pulse_cycles": 1, **c.get("source", {})})],
                       monitors=[tf.Monitor(id="at", name="at", component="Ex", center=(0, 0, 0))] + planes)
        res, _ = solver.forward(tf, p)
        _, s = samples(p)
        t = np.asarray(res.times, float)
        w, S2 = work(s, np.asarray(res.signals[:, 0], float), t, f, taper=False)
        out = sum(g * flux(res, a + sign, f) for a in "xyz" for sign, g in (("-", -1), ("+", 1)))
        _VACUUM.clear()
        _VACUUM[key] = dict(ldos=w / S2, flux_per_work=out / w)
    return _VACUUM[key]


def place(eps, region, job, k, design=None):
    """One dipole: an E component and one of its grid points in the middle zone |z| <= depth L, in the solid for
    even indices and in the air for odd ones. Returns (component, cell index, centre in micrometres, kind).
    With "site": "vacancy" it sits at the removed rod number job["index"] from the slab centre (movie.vacancies),
    "shift_a" lattice constants off the midpoint so that it lies on no symmetry element of the site; with "site":
    "rod", at a rod that is in place, chosen and shifted the same way (the same site without the vacancy). With
    "at_um" (one point per index) it sits at the grid point nearest to that point instead, whatever the network
    holds: the cell of an earlier run (its row["position"]) in a structure with other vacancies."""
    from torchfdtd.solver import field_axes
    rng = np.random.default_rng([job["seed"] % 2 ** 32, job["index"]])
    if k.get("site") in ("vacancy", "rod") and k.get("at_um"):
        at = np.asarray(k["at_um"][job["index"]], float)
    elif k.get("site") in ("vacancy", "rod"):
        from .movie import vacancies
        nodes, edges, _ = voxels.network(design, job)
        a, reach = design["a"], k.get("reach", 3.)
        if k["site"] == "vacancy":
            mid = vacancies(nodes, edges, a, job["L"], reach)
        else:
            u, v = nodes[edges[:, 0]], nodes[edges[:, 1]]
            mid = ((u + v) / 2)[abs(np.linalg.norm(u - v, axis=1) - a * math.sqrt(3) / 4) < .02 * a]
            mid = mid[np.linalg.norm(mid, axis=1) < reach * a]
            mid = mid[np.argsort(np.linalg.norm(mid, axis=1), kind="stable")]
        at = mid[job["index"]] + a * np.asarray(k.get("shift_a", (.1, .06, .03)))
    if k.get("site") in ("vacancy", "rod"):
        j = int(rng.integers(3))
        axes = [np.asarray(v, float) for v in field_axes(region, voxels.COMPONENTS[j])]
        i = tuple(int(np.argmin(abs(q - v))) for q, v in zip(axes, at))
        return voxels.COMPONENTS[j], i, tuple(float(q[n]) for q, n in zip(axes, i)), k["site"]
    solid = job["index"] % 2 == 0
    for _ in range(100000):
        j = int(rng.integers(3))
        axes = [np.asarray(v, float) for v in field_axes(region, voxels.COMPONENTS[j])]
        zone = np.flatnonzero(abs(axes[2]) <= k.get("depth", .125) * job["L"])
        i = (int(rng.integers(len(axes[0]))), int(rng.integers(len(axes[1]))), int(rng.choice(zone)))
        if (eps[i + (j,)] > 1) == solid:
            return voxels.COMPONENTS[j], i, tuple(float(a[n]) for a, n in zip(axes, i)), "solid" if solid else "air"
    require(False, "No dipole site of the wanted kind in the middle zone")


def mixed(trace, t, x0, every):
    """The trace at the source mixed down to x0 (1/um) and thinned to one complex value per `every` periods (Hann
    average over twice that): the spectrum and the decay of single lines within a few hundredths of 1/um of x0 can
    be worked out from it later. Returns the times in periods of the first value and between values, and the values
    as base64 complex64."""
    n = int(round(every * 1e-6 / (C * (t[1] - t[0]))))
    z = trace * np.exp(-2j * np.pi * x0 * C * 1e6 * (t - t[0]))
    w = np.hanning(2 * n + 1)[:-1]
    out = np.array([(z[i:i + 2 * n] * w).sum() for i in range(0, len(z) - 2 * n + 1, n)]) / w.sum()
    return dict(x0=float(x0), first=float((t[n] - t[0]) * C * 1e6), step=float(n * (t[1] - t[0]) * C * 1e6),
                data=base64.b64encode(out.astype(np.complex64).tobytes()).decode())


def ringdown(trace, s, t, centers, block):
    """ln of the band energy at the source in successive blocks of `block` periods after the pulse (Hann-windowed
    sums at each centre frequency, in 1/um). Returns (block mid-times in periods, array blocks x centres)."""
    start = pulse_end(s)
    period = 1e-6 / (C * (t[1] - t[0]))  # steps in one period of a 1 um wave
    n = int(round(block * period))
    f = np.asarray(centers) * C * 1e6
    cuts = range(start, len(trace) - n + 1, n)
    energy = [abs(dtft(trace[i:i + n] * np.hanning(n), t[i:i + n], f)) ** 2 for i in cuts]
    return [(i + n / 2) / period for i in cuts], np.log(np.maximum(np.asarray(energy).reshape(-1, len(f)), 1e-300))


def profile(m, center, W, L, a, S2, f, step=.5):
    """Mean ln of |E|^2 / |S|^2 on the plane through the dipole against distance from it (bins of `step` a, x by
    the nearest periodic image, inside the slab, out to W/2). Returns (bin centres in a, array frequencies x bins)."""
    order = np.argsort(m["frequency_hz"])
    require(np.allclose(np.asarray(m["frequency_hz"])[order], f, rtol=1e-10, atol=0), "Map frequencies")
    pts = np.asarray(m["points_um"], float)
    intensity = (abs(np.asarray(m["fields"])[order]) ** 2).sum(-1) / S2[:, None]
    dx = pts[:, 0] - center[0]
    dx -= W * np.round(dx / W)
    r = np.hypot(dx, pts[:, 2] - center[2]) / a
    which = np.where((abs(pts[:, 2]) <= L / 2) & (r < W / (2 * a)), np.floor(r / step).astype(int), -1)
    bins = [b for b in range(int(W / (2 * a) / step)) if (which == b).any()]
    ln = np.log(np.maximum(intensity, 1e-300))
    return [(b + .5) * step for b in bins], np.stack([ln[:, which == b].mean(1) for b in bins], 1)


def _axis(v):
    return [float(v[0]), float(v[1] - v[0]), len(v)]


def picture(m, S2, f, xs, L, span=12.):
    """The map plane inside the slab at the frequencies nearest `xs`: log10 of |E|^2 / |S|^2 from `hi` down over
    `span` decades as bytes (base64 of uint8, x by z, C order), with the axes as [first, step, count] in um."""
    order = np.argsort(m["frequency_hz"])
    pts = np.asarray(m["points_um"], float)
    xu, zu = np.unique(pts[:, 0].round(9)), np.unique(pts[:, 2].round(9))
    require(len(xu) * len(zu) == len(pts), "The map is not a full plane")
    at = np.searchsorted(xu, pts[:, 0].round(9)), np.searchsorted(zu, pts[:, 2].round(9))
    inside = abs(zu) <= L / 2
    pick = [int(np.argmin(abs(f - v * C * 1e6))) for v in xs]
    hi, data = [], []
    for j in pick:
        v = np.zeros((len(xu), len(zu)))
        v[at] = np.log10(np.maximum((abs(np.asarray(m["fields"])[order[j]]) ** 2).sum(-1) / S2[j], 1e-300))
        v = v[:, inside]
        hi.append(float(v.max()))
        data.append(base64.b64encode(np.round(255 * np.clip(1 + (v - v.max()) / span, 0, 1)).astype(np.uint8)
                                     .tobytes()).decode())
    return dict(x=[float(f[j] / (C * 1e6)) for j in pick], x_um=_axis(xu), z_um=_axis(zu[inside]), hi=hi, span=span,
                data=data)


def solve(c, design, job):
    """One dipole run in the sample of `job` (job["index"] picks the dipole). Returns the row for the output file.
    With "map_x" in the dipole settings the row also carries the field plane at those frequencies and the solid on
    that plane (packed bits on the grid of the dipole's component). "plane_every": n lets the planes sum every
    n-th frequency only (their sums cost more than the field update); the flux check and the decay are then
    interpolated onto the full axis, and the density of states and the ring-down, which come from the trace at the
    source, are unchanged. "taper_end": w weights the plane's sums by a Gaussian in time from the start of the run
    with a full width at half maximum of w run lengths in the squared weight: for samples whose modes outside the
    band never die out, whose plain sums carry a truncation term that does not fall with distance. "frames": the
    settings of a time record on planes through the dipole (movie.cuts, movie.record), stored as row["frames"],
    one entry per plane normal. With "through": "first" in those settings the planes pass through dipole number 0
    of the sample for every dipole, so that the runs of one sample share their planes (the same mode seen from
    two sources); distances are then from the dipole's projection onto the plane. "volume": the settings of a
    coarse record of the whole slab (movie.stack, movie.volume), stored as row["volume"]."""
    import torch
    import torchfdtd as tf
    from . import movie
    k = design["dipole"]
    if c["device"] == "cuda":
        require(torch.cuda.is_available(), "CUDA unavailable")
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    base = solver.project(tf, c, job, design)
    par = solver.parameters(c, job)
    require(list(base.region.shape) == par["shape"], "The grid does not have the expected shape.")
    L, W = job["L"], job.get("W", job["L"])
    x = solver.frequency_axis(c)
    f = x * C * 1e6
    eps, fill, sha = voxels.grid(base.region, design, job, c)
    comp, cell, center, kind = place(eps, base.region, job, k, design)
    here = float(eps[cell + (voxels.COMPONENTS.index(comp),)])
    through = place(eps, base.region, dict(job, index=0), k, design)[2] \
        if k.get("frames", {}).get("through") == "first" else center
    slabs, ys = movie.stack(tf, k["volume"], par, W, L) if k.get("volume") else ([], [])
    every = k.get("plane_every", 1)
    fp, up = f[::every], (lambda v: np.interp(x, x[::every], v))
    spec = tf.SpectrumSettings(sampling="custom", apodization="none", custom_frequencies_hz=fp.tolist())
    taper = dict(apodization="end", apodization_center=0., apodization_time_width=k["taper_end"] * par["cycles"] / (C * 1e6)) \
        if k.get("taper_end") else dict(apodization="none")
    cut = tf.FieldMonitor(id="map", name="map", normal="y", size=(W, 0, L), center=(0, center[1], 0),
                          spectrum=tf.SpectrumSettings(sampling="custom", custom_frequencies_hz=fp.tolist(), **taper),
                          record_fields=voxels.COMPONENTS, record_poynting=(), record_flux=False,
                          downsample=k.get("map_downsample", 4),
                          time_downsample=max(1, int(.1 * par["ppw"] * math.sqrt(3) / .95)))
    p = tf.Project.model_validate(base.model_copy(update=dict(
        materials=[m for m in base.materials if m.name == "air"],
        sources=[base.sources[0].model_copy(update=dict(id="dipole", name="dipole", kind="point", component=comp,
                                                        center=center, size=(0, 0, 0)))],
        monitors=[tf.Monitor(id="at", name="at", component=comp, center=center), cut]
        + (movie.cuts(tf, k["frames"], par, W, L, through) if k.get("frames") else []) + slabs
        + [m.model_copy(update=dict(record_fields=(), record_poynting=(), spectrum=spec)) for m in base.monitors
           if m.id in ("R", "T")],
    )).model_dump())
    at, s = samples(p)
    require(at == cell, "The source is not on the chosen cell")
    res, alerts = solver.forward(tf, p, eps, cut_ok=True)
    s = s[:len(res.times)]
    extra = {}
    if len(s) < par["steps"]:  # stopped before the job's time limit: every record of this row ends there
        extra["cut"] = dict(steps=len(s), planned=par["steps"], periods=float(res.times[-1] * C * 1e6))
    if k.get("frames"):
        extra["frames"] = {n: movie.record(res.field_monitor("cut" + n), n, k["frames"], W, L, design["a"], center)
                           for n in k["frames"].get("planes", "y")}
    if slabs:
        extra["volume"] = movie.volume([res.field_monitor(m.id) for m in slabs], ys, k["volume"], W, L, design["a"], center, release=True)
    if k.get("map_x"):
        from torchfdtd.solver import field_axes
        ax, _, az = (np.asarray(v, float) for v in field_axes(base.region, comp))
        solid = np.asarray(eps[:, cell[1], :, voxels.COMPONENTS.index(comp)] > 1)[:, abs(az) <= L / 2]
        extra["map"] = dict(solid=dict(x_um=_axis(ax), z_um=_axis(az[abs(az) <= L / 2]),
                                       bits=base64.b64encode(np.packbits(solid).tobytes()).decode()))
    del eps
    t, trace = np.asarray(res.times, float), np.asarray(res.signals[:, 0], float)
    vac = vacuum(tf, c)
    done, S2 = work(s, trace, t, f, taper=True)
    out = flux(res, "T", fp) - flux(res, "R", fp)
    centers = np.arange(x[0], x[-1] + 1e-9, k.get("ring_step", .01))
    times, ring = ringdown(trace, s, t, centers, k.get("block", 100))
    radii, decay = profile(res.field_monitor("map"), center, W, L, design["a"], S2[::every], fp)
    if k.get("map_x"):
        extra["map"].update(picture(res.field_monitor("map"), S2[::every], fp, k["map_x"], L))
    if every > 1:
        extra["plane_every"] = every
    if k.get("trace_every"):
        extra["trace"] = dict(mixed(trace, t, (x[0] + x[-1]) / 2, k["trace_every"]), pulse_end=float((t[pulse_end(s)] - t[0]) * C * 1e6))
    if k.get("frames"):
        extra["frames_through"] = list(through)
    return dict(extra, x=x.tolist(), kind=kind, component=comp, position=list(center), eps=here,
                ldos=(done / (here * S2) / vac["ldos"]).tolist(),
                leak=up(out / (here * done[::every]) / vac["flux_per_work"][::every]).tolist(),
                ring=dict(x=centers.round(6).tolist(), periods=np.round(times, 1).tolist(), ln=ring.round(2).tolist()),
                profile=dict(r_a=radii, ln=np.stack([up(v) for v in decay.T], 1).round(2).tolist()),
                fill=fill, project_sha=sha, warnings=alerts, late_growth=solver.late_growth(res),
                seconds=time.perf_counter() - start, updates=par["cells"] * par["steps"], device=c["device"],
                precision=c["precision"],
                peak_bytes=int(torch.cuda.max_memory_allocated()) if c["device"] == "cuda" else 0)
