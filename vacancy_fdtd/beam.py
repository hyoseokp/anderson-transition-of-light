"""Transverse spreading behind a slab lit by a point source in front of it.

A dipole in the air `GAP` before the entrance face lights a spot about that wide. Sums of Ex and Ey over a comb of
frequencies on a plane behind the slab, weighted by a Gaussian around a centre frequency and transformed back
(the convention of vacancy_fdtd.timeres), are the field there for a pulse of that band: intensity against position and
time. A band is (centre, rms width) in 1/um; its pulse lasts 1 / (2 pi width) periods (rms). Diffusion: the rms distance from the source axis grows like the square root of time until the light fills the
periodic cell (W / sqrt(6)). Localization: it stops near the localization length.
"""
import math
import time

import numpy as np

from .io import require
from . import dipole, solver, timeres, voxels

C = solver.C
GAP = .25  # micrometres from the source to the entrance face


def comb(bands, cycles):
    """Frequencies n / (2 cycles) within 4 widths of any centre: one lattice for all bands, and the inverse transform
    has period twice the run, so nothing wraps."""
    return np.unique(np.concatenate([np.arange(math.ceil((c - 4 * w) * 2 * cycles), math.floor((c + 4 * w) * 2 * cycles) + 1)
                                     for c, w in bands])) / (2 * cycles)


def spread(f, F, w, r2, bands, cycles, area):
    """For each band, against time (timeres.times, in periods of a 1 um wave from the start of the run): ln of the
    power on the plane, the rms distance from the axis and the participation diameter, in the length unit of sqrt(r2)
    and sqrt(area); and the time-summed intensity at every point. F: frequencies x points x 2 (Ex, Ey); w: area
    fraction of each point."""
    out = []
    for center, width in bands:
        t = timeres.times(dict(width=width), cycles)
        keep = np.abs(f - center) <= 4 * width
        u = np.exp(-.5 * ((f[keep] - center) / width) ** 2) * np.exp(-2j * math.pi * np.outer(t, f[keep]))
        I = sum(np.abs(u @ F[keep][:, :, j]) ** 2 for j in (0, 1)) * w
        P = np.maximum(I.sum(1), 1e-300)
        out.append(dict(center=center, width=width, t0=float(t[0]), dt=float(t[1] - t[0]), ln_power=np.log(P),
                        radius=np.sqrt(I @ r2 / P), total=I.sum(0) / w,
                        diameter=2 * np.sqrt(area * P ** 2 / np.maximum((I ** 2 / w).sum(1), 1e-300) / math.pi)))
    return out


def solve(c, design, job):
    """One run in the sample of `job`; job["index"] picks where on the entrance face the source sits. Returns the
    row for the output file: per band the curves of spread() in units of a, and ln of the time-summed intensity
    against distance from the axis (bins of a / 2)."""
    import torch
    import torchfdtd as tf
    from torchfdtd.solver import field_axes
    k = design["dipole"]["beam"]
    if c["device"] == "cuda":
        require(torch.cuda.is_available(), "CUDA unavailable")
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    base = solver.project(tf, c, job, design)
    par = solver.parameters(c, job)
    require(list(base.region.shape) == par["shape"], "The grid does not have the expected shape.")
    L, W, a = job["L"], job.get("W", job["L"]), design["a"]
    xy = (np.random.default_rng([job["seed"] % 2 ** 32, job["index"], 7]).random(2) - .5) * W
    spec = tf.SpectrumSettings(sampling="custom", apodization="none",
                               custom_frequencies_hz=(comb(k["bands"], par["cycles"]) * C * 1e6).tolist())
    plane = tf.FieldMonitor(id="exit", name="exit", normal="z", size=(W, W, 0), center=(0, 0, L / 2 + .30), spectrum=spec,
                            record_fields=("Ex", "Ey"), record_poynting=(), record_flux=False,
                            downsample=k.get("downsample", 8),
                            time_downsample=max(1, int(.2 * par["ppw"] * math.sqrt(3) / .95)))
    p = tf.Project.model_validate(base.model_copy(update=dict(
        materials=[m for m in base.materials if m.name == "air"],
        sources=[base.sources[0].model_copy(update=dict(id="dipole", name="dipole", kind="point", component="Ex",
                                                        center=(float(xy[0]), float(xy[1]), -L / 2 - GAP),
                                                        size=(0, 0, 0)))],
        monitors=[plane])).model_dump())
    cell, _ = dipole.samples(p)
    at = [float(np.asarray(v, float)[i]) for v, i in zip(field_axes(base.region, "Ex"), cell)]
    eps, fill, sha = voxels.grid(base.region, design, job, c)
    res, alerts = solver.forward(tf, p, eps)
    del eps
    m = res.field_monitor("exit")
    require(list(m["components"]) == ["Ex", "Ey"], "Exit plane components")
    order = np.argsort(m["frequency_hz"])
    w = np.asarray(m["weights"], float)
    d = np.asarray(m["points_um"], float)[:, :2] - at[:2]
    d -= W * np.round(d / W)
    r = np.hypot(d[:, 0], d[:, 1]) / a
    curves = spread(np.asarray(m["frequency_hz"])[order] * 1e-6 / C, np.asarray(m["fields"])[order], w / w.sum(),
                    r ** 2, k["bands"], par["cycles"], (W / a) ** 2)
    ring = np.floor(2 * r).astype(int)
    rings = [b for b in range(int(W / a)) if (ring == b).any()]
    return dict(kind="beam", position=at, r_a=[(b + .5) / 2 for b in rings],
                beam=[dict(center=v["center"], width=v["width"], t0=v["t0"], dt=v["dt"], ln_power=v["ln_power"].round(3).tolist(),
                           radius_a=v["radius"].round(3).tolist(), diameter_a=v["diameter"].round(3).tolist(),
                           ln_profile=[round(float(np.log(max(v["total"][ring == b].mean(), 1e-300))), 3) for b in rings])
                      for v in curves],
                fill=fill, project_sha=sha, warnings=alerts, late_growth=solver.late_growth(res),
                seconds=time.perf_counter() - start, updates=par["cells"] * par["steps"], device=c["device"],
                precision=c["precision"],
                peak_bytes=int(torch.cuda.max_memory_allocated()) if c["device"] == "cuda" else 0)
