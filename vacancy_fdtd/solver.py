"""Transmission and reflection of a slab by FDTD (TorchFDTD), normalised by a run of the empty box."""
import gc
import math
import os
import threading
import time
import numpy as np

from .io import require, digest
from . import timeres, voxels

C = 299792458.
RADIUS = 1.0 / (2 * math.pi)  # wavelength_0 = 1 micrometre
# The empty box depends on the grid only, not on the sample. The last one is kept, so that it is solved once per grid.
_EMPTY = {}
PREFLIGHT_STEPS = 200_000  # a longer run is timed first (preflight) and reports its progress while it runs


def late_growth(result):
    """Final over minimum post-source state norm: about 1 for a clean decay, large when a mode grows late."""
    rel = [d["relative_norm"] for d in result.summary.get("diagnostics", []) if d["source_finished"]]
    return float(rel[-1] / min(rel)) if rel and min(rel) > 0 else None


def frequency_axis(c):
    return np.linspace(*c["band"], c["bins"])


def parameters(c, job):
    ppw = c["ppw"]
    cycles = c["cycles"]
    if isinstance(cycles, dict):  # a run length for each thickness
        cycles = cycles[str(job["L"])]
    pml = c["pml"]
    variant = job["variant"]
    if variant == "mesh":
        ppw = math.ceil(ppw * 4/3)
    if variant == "time":
        cycles *= 2
    if variant == "pml":
        pml = math.ceil(pml * 1.5)
    # One air wavelength on either side ("gap", in wavelengths), *plus* PML. Width W (periodic in x, y) defaults to L.
    lateral = ppw * job.get("W", job["L"])
    shape = [lateral, lateral, ppw * job["L"] + 2*(round(ppw*c.get("gap", 1))+pml)]
    steps = math.ceil(cycles * ppw * math.sqrt(3) / .95)
    # The empty box only has to let the pulse pass: "reference_cycles" periods beyond the transit, when given.
    short = steps if "reference_cycles" not in c else min(steps, math.ceil(
        (c["reference_cycles"] + shape[2] / ppw) * ppw * math.sqrt(3) / .95))
    return dict(ppw=ppw, cycles=cycles, pml=pml, shape=shape,
                cells=math.prod(shape), steps=steps, reference_steps=short)


def dielectric(tf, design):
    """The dielectric of the rods."""
    return tf.Material(name="dielectric", index=design["n"])


def time_monitor(tf, c, job, k):
    """Dense DFT fields on the exit plane, for T(t) after the run (vacancy_fdtd.timeres). Sampled every 0.1 period."""
    tr, L, W = c["timeres"], job["L"], job.get("W", job["L"])
    spec = tf.SpectrumSettings(sampling="custom", apodization="none",
                               custom_frequencies_hz=(timeres.comb(tr, k["cycles"])*C*1e6).tolist())
    return tf.FieldMonitor(id="Tt", name="Tt", normal="z", size=(W,W,0), center=(0,0,L/2+.30), spectrum=spec,
                           record_poynting=(), record_fields=tuple(timeres.COMPONENTS),
                           time_downsample=max(1, int(.1*k["ppw"]*math.sqrt(3)/.95)),
                           downsample=tr.get("downsample", 1))


def exit_fields(result):
    m = result.field_monitor("Tt")
    require(list(m["components"]) == timeres.COMPONENTS, "Time monitor components")
    order = np.argsort(m["frequency_hz"])
    return np.asarray(m["frequency_hz"])[order]*1e-6/C, np.asarray(m["fields"])[order], np.asarray(m["weights"])


def project(tf, c, job, design):
    k = parameters(c, job)
    L, W, m, p = job["L"], job.get("W", job["L"]), k["ppw"], k["pml"]
    pad = c.get("gap", 1) + p/m
    faces = {a+"_"+s: tf.BoundaryFace(kind="periodic")
             for a in ("x","y") for s in ("min","max")}
    if c.get("z_pml"):
        # CPML settings of the open faces (BoundaryFace fields: alpha, kappa, sigma_scale, ...). With the default
        # (alpha about 0) a low-frequency mode bound to a wide scattering slab grows after about 1,000 periods.
        faces.update({"z_"+s: tf.BoundaryFace(kind="pml", **c["z_pml"]) for s in ("min","max")})
    spec = tf.SpectrumSettings(sampling="custom", apodization="none",
                               custom_frequencies_hz=(frequency_axis(c)*C*1e6).tolist())
    region = tf.Region(dimension="3d", size=(W,W,L+2*pad), mesh=1/m, steps=k["steps"],
                       backend=c["device"], precision=c["precision"], material_sampling="yee",
                       courant_factor=.95, pml_cells=p, boundaries=tf.Boundaries(**faces),
                       memory_mode="resident", execution_mode="resident",
                       cuda_kernel="fused" if c["device"]=="cuda" else "torch",
                       snapshot_interval=min(10000,k["steps"]))
    return tf.Project(name="Transport", region=region,
            materials=[dielectric(tf, design),tf.Material(name="air",index=1.)],
            sources=[tf.Source(id="plane",kind="plane",normal="z",component="Ex",
                               **{"wavelength":1.,"pulse_cycles":1,**c.get("source",{})},
                               center=(0,0,-L/2-.65),size=(W,W,0))],
            monitors=[tf.FieldMonitor(id=name,name=name,normal="z",size=(W,W,0),
                          center=(0,0,z),spectrum=spec,record_poynting=(),
                          time_downsample=c.get("monitor_downsample",1),
                          record_fields=("Ex","Ey","Hx","Hy") if name=="R" else ())
                      for name,z in (("R",-L/2-.30),("T",L/2+.30))]
                     + ([time_monitor(tf, c, job, k)] if c.get("timeres") else []))


def forward(tf, p, eps=None, cut_ok=False):
    """One native run of project p, returning (result, warnings). With eps, our own Yee-sampled permittivity
    (Nx, Ny, Nz, 3) replaces the plan's cached material before the run: a private hook of torchfdtd 1.8.2, checked
    against the structure path. With cut_ok, a long run that a time limit (FDTD_JOB_END) would kill is
    stopped FDTD_RESERVE_MIN minutes (default 40) before that limit and returns what it has: result.times is then
    shorter than the planned steps, the warnings say so, and the caller must treat the record as cut. Such a run is
    not timed first: its projected time is the plan's (FDTD_CELL_RATE, cell updates per second)."""
    import torch
    from torchfdtd.solver import estimate
    admission = estimate(p)
    long = p.region.steps >= PREFLIGHT_STEPS
    rate = float(os.environ.get("FDTD_CELL_RATE", 0))
    need = None if not long else math.prod(p.region.shape) * p.region.steps / rate if cut_ok and rate else preflight(tf, p, eps)
    if long and torch.cuda.is_available():  # a refusal for memory can then be told from the log: ours or another process's
        free, total = torch.cuda.mem_get_info()
        print(f"[run] GPU memory {free / 2 ** 30:.1f} of {total / 2 ** 30:.1f} GiB free; the run is estimated at "
              f"{admission['estimated_memory_mb'] / 1024:.1f} GiB", flush=True)
    end = float(os.environ.get("FDTD_JOB_END", 0))
    stop, cancel = threading.Event(), threading.Event() if cut_ok and long and end else None
    if long:
        threading.Thread(target=_beat, args=(need, stop, cancel, end), daemon=True).start()
    try:
        result = _native(tf, p, eps, cancel)
    finally:
        stop.set()
    alerts = list(admission.get("warnings", []))[:8]
    if len(result.times) < p.region.steps:
        alerts.append(f"CUT: stopped at step {len(result.times)} of {p.region.steps} before the job's time limit")
        print("[run] " + alerts[-1], flush=True)
    return result, alerts


def _native(tf, p, eps, cancel=None):
    sim = tf.Simulation(p)
    if eps is not None:
        from torchfdtd.plan import SampledMaterial
        require(tuple(eps.shape) == (*p.region.shape, 3), "Permittivity grid shape")
        ours = sim.plan.__dict__["material"] = SampledMaterial(eps, {}, np.full(eps.shape, -1, np.int32), None)
    result = sim.run(monitors_only=True, cancel=cancel)
    require(eps is None or sim.plan.__dict__.get("material") is ours, "The permittivity grid was dropped by a rebuilt plan")
    require(len(result.times) == p.region.steps or (cancel is not None and cancel.is_set() and len(result.times)),
            "Early termination")
    return result


def preflight(tf, p, eps):
    """Projected seconds of the run of p, from short runs of the same grid, sources and monitors. The native run prints
    nothing and keeps no checkpoint, so a run that cannot end before a time limit (FDTD_JOB_END, epoch seconds,
    optional) stops here, after minutes, instead of at the limit with nothing saved. The first short run
    carries the one-off start-up cost; the difference of the next two removes the set-up time of a run."""
    import torch
    n = max(300, p.region.steps // 2000)

    def timed(steps):
        q = tf.Project.model_validate(p.model_copy(update=dict(region=p.region.model_copy(update=dict(
            steps=steps, snapshot_interval=min(p.region.snapshot_interval, steps))))).model_dump())
        start = time.perf_counter()
        _native(tf, q, eps)
        took = time.perf_counter() - start
        gc.collect()  # a short run's monitors are gone before the next run allocates its own
        if torch.cuda.is_available():  # its blocks stay in torch's cache and count as used when the next run is admitted
            torch.cuda.empty_cache()
        return took
    try:
        timed(n)
        short, long = timed(n), timed(3 * n)
    except Exception as e:  # a failed timing must never cost the run itself
        print(f"[preflight] skipped: {e!r}", flush=True)
        return None
    need = max(long - short, 0.) / (2 * n) * p.region.steps + short
    end = float(os.environ.get("FDTD_JOB_END", 0))
    left = end - time.time()
    print(f"[preflight] {1e3 * max(long - short, 0.) / (2 * n):.2f} ms per step: {p.region.steps} steps need about {need / 60:.0f} min"
          + (f"; {left / 60:.0f} min left in the job" if end else ""), flush=True)
    require(not end or need * 1.05 + 600 < left,
            f"PREFLIGHT: the run needs about {need / 60:.0f} min and the job has {left / 60:.0f} min left")
    return need


def _beat(need, stop, cancel=None, end=0., every=600., tick=15.):
    """Progress lines of a long native run, against its projected time when the preflight gave one. With `cancel`,
    sets it FDTD_RESERVE_MIN minutes before the job's time limit `end` (epoch seconds): the run then returns what it
    has and the minutes left are for working out and saving the record."""
    reserve = 60 * float(os.environ.get("FDTD_RESERVE_MIN", 40))
    start, said = time.perf_counter(), 0.
    while not stop.wait(tick):
        gone = time.perf_counter() - start
        if cancel is not None and not cancel.is_set() and time.time() > end - reserve:
            cancel.set()
            print(f"[run] stopping after {gone / 60:.0f} min, {reserve / 60:.0f} min before the job's time limit", flush=True)
        if gone - said >= every:
            said = gone
            print(f"[run] {gone / 60:.0f} min" + (f" of about {need / 60:.0f} ({100 * gone / need:.0f}%)" if need else
                                                  ", no projection (the preflight was skipped)"), flush=True)


def solve(c, design, job, slab=False, single=False):
    import torch
    import torchfdtd as tf
    from torchfdtd.solver import voxelize
    require(tf.__version__ == "1.8.2", "This code needs torchfdtd 1.8.2.")
    if c["device"]=="cuda":
        require(torch.cuda.is_available(), "CUDA unavailable")
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    W = job.get("W", job["L"])
    ref = project(tf,c,job,design)
    k = parameters(c, job)
    require(list(ref.region.shape) == k["shape"], "The grid does not have the expected shape.")
    blank = tf.Project.model_validate(ref.model_copy(update=dict(
        materials=[m for m in ref.materials if m.name=="air"])).model_dump())
    empty = blank
    if k["reference_steps"] != k["steps"]:
        # The time-resolved record needs only the incident pulse of the empty box, which is complete once the pulse has
        # left, like the flux sums (both checked against a full-length reference in tests/test_simulation.py).
        empty = tf.Project.model_validate(blank.model_copy(update=dict(region=blank.region.model_copy(update=dict(
            steps=k["reference_steps"], snapshot_interval=min(10000, k["reference_steps"]))))).model_dump())
    reused = empty.content_hash() in _EMPTY
    if not reused:
        _EMPTY.clear()
        _EMPTY[empty.content_hash()] = forward(tf, empty)
    air, warnings = _EMPTY[empty.content_hash()]
    if c.get("timeres"):
        f0, F0, w0 = exit_fields(air)
    x = frequency_axis(c)
    records = []

    def reference(res, name):
        """The empty-box record. A short reference has another duration, which torchfdtd refuses by its run
        signature; its unapodized sums are complete once the pulse has left, so the sample's signature is given
        to it here (checked against a full-length reference in tests/test_simulation.py)."""
        m = air.field_monitor(name)
        return m if empty is blank else {**m, "run_signature": res.field_monitor(name)["run_signature"]}

    def measure(res, alerts, fill, sha):
        t = tf.normalize_flux(res.field_monitor("T"),reference(res, "T"))
        r = tf.normalize_flux(res.field_monitor("R"),reference(res, "R"),subtract_incident=True)
        ind = np.argsort(t["frequency_hz"])
        require(np.allclose(np.asarray(t["frequency_hz"])[ind]*1e-6/C,x,rtol=1e-10,atol=0),
                "Frequency grid mismatch")
        require(np.array_equal(t["frequency_hz"],r["frequency_hz"]), "R and T axes differ")
        valid = np.asarray(t["valid"]) & np.asarray(r["valid"])
        # No interpolation, clipping or silent deletion of bad frequencies.
        require(valid.all(), "REFERENCE: source support failed for at least one frequency")
        rec = dict(T=np.asarray(t["ratio"])[ind].tolist(),
                   R=(-np.asarray(r["ratio"])[ind]).tolist(),valid=valid[ind].tolist(),
                   fill=fill,project_sha=sha,warnings=alerts,late_growth=late_growth(res),
                   seconds=float(res.summary["seconds"]))
        if c.get("timeres"):
            f1, F1, w1 = exit_fields(res)
            require(np.array_equal(f0, f1) and np.array_equal(w0, w1), "Time monitor grids differ")
            rec["timeres"] = timeres.curves(c["timeres"], f0, F1, F0, w0, k["cycles"])
            rec["fine"] = timeres.spectrum(f0, F1, F0, w0)
        return rec
    for arm_index in range(1 if slab or single else 2):
        sample = ref.model_copy(deep=True)
        if design.get("generator") in voxels.GENERATORS and not slab:
            eps, fill, sha = voxels.grid(blank.region, design, job, c)
            res, alerts = forward(tf, blank, eps)
            del eps
            records.append(measure(res, alerts, fill, sha))
            continue
        if slab:
            # Avoid a surface through the Ex/Ey sample planes.
            sample.structures = [tf.Structure(id="slab",center=(0,0,.5/k["ppw"]),
                                   size=(W,W,.25), material="dielectric")]
        else:
            raise ValueError(f"unknown generator {design.get('generator')}")
        sample = tf.Project.model_validate(sample.model_dump())
        eps,_ = voxelize(sample)
        fill = float(np.count_nonzero(eps>1.0001)/(3*(W*k["ppw"])**2*(job["L"]*k["ppw"])))
        del eps
        res, alerts = forward(tf, sample)
        records.append(measure(res, alerts, fill, sample.content_hash()))
    return dict(kind="TORCHFDTD",x=x.tolist(),arms=records,reference_sha=empty.content_hash(),
                reference_reused=reused,reference_warnings=warnings,version=tf.__version__,torch=str(torch.__version__),
                numpy=np.__version__,device=(torch.cuda.get_device_name() if c["device"]=="cuda" else "cpu"),
                duration_s=time.perf_counter()-t0,mesh=k,peak_torch_bytes=(
                    int(torch.cuda.max_memory_allocated()) if c["device"]=="cuda" else None))


def slab_test(device):
    """Reference plus dielectric slab. Keep this separate from transport data."""
    result = solve(dict(device=device,ppw=32,cycles=48,pml=12,bins=7,band=[.91,1.09],
                        precision="float64"), {"n":1.5}, {"variant":"base","L":1}, slab=True)
    arm = result["arms"][0]
    x = np.asarray(result["x"])
    exact = 1/(1+((1.5**2-1)/3)**2*np.sin(2*np.pi*1.5*.25*x)**2)
    err = float(max(abs(np.asarray(arm["T"])-exact)))
    balance = float(max(abs(np.asarray(arm["T"])+np.asarray(arm["R"])-1)))
    result.update(analytic_error=err,balance=balance,passed=err<.02 and balance<.02)
    return result

