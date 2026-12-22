"""Runs the samples of a specification one after another and writes one row for each."""
import numpy as np

from .io import BASE, digest, read, require, write


def seed_of(spec, case, L, i):
    """A case with "sample" is pinned to that one sample: every index of it uses the same structure."""
    return int(digest([spec["seed"], case.get("seed_as", case["id"]), L, case.get("sample", i)])[:15], 16)


def width_of(spec, case, L):
    """Sample width: a fixed `width` (case, then spec), else `lateral` times the thickness."""
    return case.get("width", spec.get("width", spec.get("lateral", 1) * L))


def tasks_of(spec):
    """Every (case, L, index) of a spec, in run order. A case with "first" starts at that sample index."""
    return [(case, L, i) for case in spec["cases"] for L in case.get("sizes", spec["sizes"])
            for i in range(case.get("first", 0), case.get("first", 0) + case.get("count", spec["count"]))]


def job_of(spec, case, L, i):
    return dict(id=f"{case['id']}-L{L:02d}-{i:04d}", L=L, W=width_of(spec, case, L),
                seed=seed_of(spec, case, L, i), variant="base")


def run(spec_path, out, only=None, tasks=None):
    """tasks: "CASE:L:INDEX" strings, run exactly these in this order (one process, so the empty box is reused)."""
    from .solver import solve
    spec = read(spec_path)
    sim = {**read(BASE / spec["base"]), **spec["grid"]}
    data = read(out) if out.exists() else dict(spec=spec, rows=[])
    require(data["spec"] == spec, "The output file belongs to another specification. Give a new --out.")
    done = {(r["case"], r["L"], r["index"]) for r in data["rows"]}
    require(not only or set(only) <= {c["id"] for c in spec["cases"]}, f"Unknown case in {only}")
    todo = [t for t in tasks_of(spec) if not only or t[0]["id"] in only]
    if tasks:
        by = {f"{c['id']}:{L}:{i}": (c, L, i) for c, L, i in todo}
        require(all(t in by for t in tasks), f"Unknown task in {[t for t in tasks if t not in by]}")
        todo = [by[t] for t in tasks]
    for case, L, i in todo:
        if (case["id"], L, i) in done:
            continue
        cfg = {**sim, **case.get("grid", {})}
        job = dict(id=f"{case['id']}-L{L:02d}-{i:04d}", L=L, W=width_of(spec, case, L),
                   seed=seed_of(spec, case, L, i), variant="base")
        if case.get("dipole"):  # a point dipole instead of a plane wave: inside (dipole) or in front (beam)
            from . import beam, dipole, movie
            row = (movie if case["dipole"].get("movie") else beam if case["dipole"].get("beam") else dipole).solve(cfg, case, dict(job, index=i))
            data["rows"].append(dict(case=case["id"], L=L, W=job["W"], index=i, seed=job["seed"], **row))
            write(out, data)
            print(f"{job['id']}: {row['seconds']:.0f} s, {row['kind']}" + ("" if row["kind"] in ("beam", "movie") else
                  f" {row['component']}, median density of states {np.median(row['ldos']):.3g}"), flush=True)
            continue
        res = solve(cfg, case, job, single=True)
        arm, k = res["arms"][0], res["mesh"]
        data["rows"].append(dict(case=case["id"], L=L, W=job["W"], index=i, seed=job["seed"], x=res["x"], T=arm["T"],
                                 R=arm["R"], fill=arm["fill"], timeres=arm.get("timeres"), fine=arm.get("fine"), late_growth=arm.get("late_growth"),
                                 seconds=res["duration_s"],
                                 updates=(1 if res["reference_reused"] else 2) * k["cells"] * k["steps"],
                                 device=res["device"], precision=cfg["precision"],
                                 peak_bytes=res["peak_torch_bytes"]))
        write(out, data)
        print(f"{job['id']}: {res['duration_s']:.0f} s, mean ln T {np.mean(np.log(np.maximum(arm['T'], 1e-300))):.2f},"
              f" fill {arm['fill']:.3f}", flush=True)
    return data
