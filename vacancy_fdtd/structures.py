"""Diamond rod networks with rods removed at random: nodes, edges and rod radius of every sample of a specification."""
import math

import numpy as np

from .io import require


def diamond(W, L, a, seed, offset=None):
    """Diamond rod network: nodes and bonds, periodic in x and y (W / a an integer), two cells beyond each face.
    The lattice sits at a random place within one cell, or at `offset` (micrometres) when given: with a / 4 a whole
    number of grid cells, an offset of zero puts every node on a grid point, so all rods of the four directions
    are voxelised alike."""
    require(abs(W / a - round(W / a)) < 1e-9, "diamond: W / a must be an integer")
    nx, nz = round(W / a), math.ceil(L / a) + 4
    cells = np.stack(np.meshgrid(np.arange(nx), np.arange(nx), np.arange(nz), indexing="ij"), -1).reshape(-1, 3) * 4
    A = (cells[:, None, :] + np.array([[0, 0, 0], [0, 2, 2], [2, 0, 2], [2, 2, 0]])[None]).reshape(-1, 3)
    B = A + 1
    period = np.array([4 * nx, 4 * nx, 10 ** 9])
    index = {tuple(p % period): i for i, p in enumerate(np.concatenate([A, B]))}
    edges = [(i, index[tuple(q)]) for i, p in enumerate(A)
             for q in ((p + d) % period for d in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))) if tuple(q) in index]
    shift = np.random.default_rng([seed, 5]).uniform(0, a, 3) if offset is None else np.asarray(offset, float)
    nodes = np.concatenate([A, B]) * a / 4 + shift - [W / 2, W / 2, nz * a / 2]
    nodes[:, :2] = (nodes[:, :2] + W / 2) % W - W / 2
    return nodes, np.asarray(edges)


_RADIUS = {}


def diamond_radius(fill):
    """Rod radius in units of a for a bulk diamond network of the given fill (bisection on a fine raster)."""
    from .voxels import rods_mask
    if fill not in _RADIUS:
        nodes, edges = diamond(2., 2., 1., 0)
        x = (np.arange(64) + .5) / 32 - 1
        lo, hi = .02, .4
        for _ in range(14):
            r = (lo + hi) / 2
            f = float(rods_mask(nodes[edges[:, 0]], nodes[edges[:, 1]], r, x, x, x, 2.).float().mean())
            lo, hi = (r, hi) if f < fill else (lo, r)
        _RADIUS[fill] = (lo + hi) / 2
    return _RADIUS[fill]


def _key(case, job):
    return (case.get("lattice"), case["fill"], case.get("radius_over_a"),
            case.get("jitter"), case.get("vacancy"), case.get("vacancy_nodes"), case.get("vacancy_centre"), job["L"], job["W"],
            job["seed"], tuple(case.get("lattice_offset") or ()) or None, repr(sorted((case.get("vacancy_within") or {}).items())))


def sample(case, job):
    """Nodes, edges and rod radius (micrometres) of one network sample, with what was measured on it. With "jitter",
    every node is then moved by a Gaussian of that rms length (in a); the rods follow, and their radius is rescaled
    so that the total rod volume stays. With "vacancy", that fraction of the rods, picked at random, is then taken
    out, and with "vacancy_nodes" every rod of that fraction of the nodes, with the same rescaling. With
    "vacancy_centre", that number of rods nearest to the slab centre is taken out (a single defect for 1). With
    "vacancy_within" (centre_a, radius_a; units of a), only those rods of "vacancy" whose midpoint lies within that
    distance of the point are taken out and the others are put back, at the rod radius of the full set: the cluster of
    vacancies around one place, on its own in the crystal."""
    nodes, edges, radius, info = _sample(case, job)

    def total(p, e=None):
        e = edges if e is None else e
        d = p[e[:, 0]] - p[e[:, 1]]
        d[:, :2] -= job["W"] * np.round(d[:, :2] / job["W"])
        return np.linalg.norm(d, axis=1).sum()
    if case.get("jitter"):
        moved = nodes + np.random.default_rng([job["seed"], 11]).normal(0, case["jitter"] * case["a"] / math.sqrt(3), nodes.shape)
        radius *= math.sqrt(total(nodes) / total(moved))
        nodes, info = moved, dict(info, radius_over_a=radius / case["a"], jitter=case["jitter"])
    for key, salt in (("vacancy", 13), ("vacancy_nodes", 17)):
        if case.get(key):
            pick = np.random.default_rng([job["seed"], salt]).permutation(len(edges if key == "vacancy" else nodes))
            pick = pick[:round(case[key] * len(pick))]
            kept = np.flatnonzero(~np.isin(np.arange(len(edges)), pick) if key == "vacancy" else ~np.isin(edges, pick).any(1))
            radius *= math.sqrt(total(nodes) / total(nodes, edges[kept]))
            if key == "vacancy" and case.get("vacancy_within"):
                w = case["vacancy_within"]
                d = nodes[edges[:, 1]] - nodes[edges[:, 0]]
                d[:, :2] -= job["W"] * np.round(d[:, :2] / job["W"])
                off = nodes[edges[:, 0]] + d / 2 - case["a"] * np.asarray(w["centre_a"], float)
                off[:, :2] -= job["W"] * np.round(off[:, :2] / job["W"])
                far = np.linalg.norm(off, axis=1) > w["radius_a"] * case["a"]
                kept = np.flatnonzero(~np.isin(np.arange(len(edges)), pick) | far)
                info = dict(info, vacancy_within=w)
            edges, info = edges[kept], dict(info, radius_over_a=radius / case["a"], **{key: case[key]})
    if case.get("vacancy_centre"):
        d = nodes[edges[:, 1]] - nodes[edges[:, 0]]
        d[:, :2] -= job["W"] * np.round(d[:, :2] / job["W"])  # rods across the periodic sides
        mid = np.linalg.norm(nodes[edges[:, 0]] + d / 2, axis=1)
        kept = np.sort(np.argsort(mid, kind="stable")[case["vacancy_centre"]:])
        radius *= math.sqrt(total(nodes) / total(nodes, edges[kept]))
        edges, info = edges[kept], dict(info, radius_over_a=radius / case["a"], vacancy_centre=case["vacancy_centre"])
    return nodes, edges, radius, info


def _sample(case, job):
    require(case.get("lattice") == "diamond", "Only the diamond lattice is supported")
    nodes, edges = diamond(job["W"], job["L"], case["a"], job["seed"], case.get("lattice_offset"))
    r = diamond_radius(case["fill"])
    return nodes, edges, r * case["a"], dict(radius_over_a=r)


def prepare(rd, spec):
    """Write every network sample that the specification needs and check the structure of each design, on the CPU.
    Returns {design id: diagnostics with ok}."""
    from . import jobs
    geom = rd / "geom"
    ppw = spec["grid"]["ppw"]
    out, seen, todo = {}, {}, {}
    for case, L, i in jobs.tasks_of(spec):
        if case["generator"] == "network4":
            job = jobs.job_of(spec, case, L, i)
            todo.setdefault(_key(case, job), (case, job))
    if len(todo) > 8:  # large networks take tens of seconds each
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(min(8, len(todo))) as pool:
            seen = dict(zip(todo, pool.map(sample, *zip(*todo.values()))))
    for case, L, i in jobs.tasks_of(spec):
        job = jobs.job_of(spec, case, L, i)
        first = case["id"] not in out
        if case["generator"] == "network4":
            geom.mkdir(exist_ok=True)
            key = _key(case, job)
            if key not in seen:
                seen[key] = sample(case, job)
            nodes, edges, radius, info = seen[key]
            np.savez_compressed(geom / f"{job['id']}.npz", nodes=np.asarray(nodes, np.float32),
                                edges=np.asarray(edges, np.int32), radius=radius, W=job["W"], L=job["L"])
            if first:
                d = dict(info, rod_diameter_cells=2 * radius * ppw, rods=len(edges))
                d["ok"] = abs(d.get("fill", case["fill"]) - case["fill"]) <= .01
                d["thin"] = d["rod_diameter_cells"] < 4
                out[case["id"]] = d
    return out
