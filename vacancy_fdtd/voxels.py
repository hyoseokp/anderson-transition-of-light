"""Permittivity on the Yee grid for samples that are not unions of TorchFDTD solids: rod networks and plates.

grid() returns the (Nx, Ny, Nz, 3) diagonal permittivity that vacancy_fdtd.solver hands to the native solver. The sample is
sampled at each E component's own points (staircase, the same rule as material_sampling="yee" for solids).
"""
import hashlib
import math

import numpy as np

from .io import BASE, require

GENERATORS = ("network4", "block")
COMPONENTS = ("Ex", "Ey", "Ez")


def rods_mask(p0, p1, radius, x, y, z, W, device="cpu", chunk=400):
    """True within `radius` of any segment p0-p1 (capsules, so junctions are round). x and y wrap with period W;
    a segment is taken along its minimum image. x, y, z are uniform axes of one field component."""
    import torch
    dt = torch.float32
    X, Y, Z = (torch.as_tensor(np.asarray(v, float), dtype=torch.float64, device=device) for v in (x, y, z))
    n = [len(x), len(y), len(z)]
    step = [float(v[1] - v[0]) for v in (X, Y, Z)]
    origin = [float(v[0]) for v in (X, Y, Z)]
    require(abs(n[0] * step[0] - W) < 1e-6 * W and abs(n[1] * step[1] - W) < 1e-6 * W, "rods: x-y axes must span W")
    a = torch.as_tensor(np.asarray(p0, float), dtype=torch.float64, device=device)
    d = torch.as_tensor(np.asarray(p1, float), dtype=torch.float64, device=device) - a
    d[:, :2] -= W * torch.round(d[:, :2] / W)
    reach = float(d.norm(dim=1).max()) / 2 + radius
    off = [torch.arange(-math.ceil(reach / s) - 1, math.ceil(reach / s) + 2, device=device) for s in step]
    out = torch.zeros(n[0] * n[1] * n[2], dtype=torch.bool, device=device)
    for i in range(0, len(a), chunk):
        A, D = a[i:i + chunk], d[i:i + chunk]
        mid = A + D / 2
        idx = [torch.round((mid[:, j] - origin[j]) / step[j]).long()[:, None] + off[j][None, :] for j in range(3)]
        rel = [(origin[j] + idx[j] * step[j] - A[:, j:j + 1]).to(dt) for j in range(3)]  # point minus segment start
        Df = D.to(dt)
        dot = (rel[0][:, :, None, None] * Df[:, 0, None, None, None] + rel[1][:, None, :, None] * Df[:, 1, None, None, None]
               + rel[2][:, None, None, :] * Df[:, 2, None, None, None])
        t = (dot / (Df ** 2).sum(1)[:, None, None, None]).clamp(0, 1)
        dist2 = ((rel[0][:, :, None, None] - t * Df[:, 0, None, None, None]) ** 2
                 + (rel[1][:, None, :, None] - t * Df[:, 1, None, None, None]) ** 2
                 + (rel[2][:, None, None, :] - t * Df[:, 2, None, None, None]) ** 2)
        ok = (dist2 <= radius ** 2) & ((idx[2] >= 0) & (idx[2] < n[2]))[:, None, None, :]
        flat = ((idx[0] % n[0])[:, :, None, None] * n[1] + (idx[1] % n[1])[:, None, :, None]) * n[2] \
            + idx[2].clamp(0, n[2] - 1)[:, None, None, :]
        out[flat[ok]] = True
    return out.view(*n)


def network(design, job):
    """Nodes, edges and rod radius of one sample (written by structures.prepare)."""
    data = np.load(BASE / design["geometry"] / f"{job['id']}.npz")
    require(abs(float(data["W"]) - job["W"]) < 1e-9 and abs(float(data["L"]) - job["L"]) < 1e-9, "Network sample size")
    return data["nodes"], data["edges"], float(data["radius"])


def rod_ends(nodes, mid, W):
    """Ends of the removed rod whose midpoint is `mid` (um): the two nodes half a bond from it (x and y periodic)."""
    d = np.asarray(nodes, float) - np.asarray(mid, float)
    d[:, :2] -= W * np.round(d[:, :2] / W)
    r = np.linalg.norm(d, axis=1); near = np.argsort(r)[:2]
    require(abs(r[near[1]] - r[near[0]]) < 1e-3 * r[near[0]] + 1e-6 and np.allclose(d[near[0]], -d[near[1]], atol=1e-4),
            f"refill: no rod has its midpoint at {mid}")
    return np.asarray(mid, float) + d[near[0]], np.asarray(mid, float) + d[near[1]]


def layers(z, L):
    """Points of one z axis inside the slab, -L/2 <= z < L/2. With |z| <= L/2 the rounding of z decided which face
    plane of the tangential components stayed, and at some domain heights both did (one layer more)."""
    z = np.asarray(z, float)
    return (z > -L / 2 - 1e-9) & (z < L / 2 - 1e-9)


def grid(region, design, job, c):
    """(permittivity (Nx, Ny, Nz, 3), dielectric fill inside |z| <= L/2, sha256 of the three masks)."""
    import torch
    from torchfdtd.solver import field_axes
    device = "cuda" if c["device"] == "cuda" else "cpu"
    job = {**job, "W": job.get("W", job["L"])}
    kind, L, W = design["generator"], job["L"], job["W"]
    if kind == "network4":
        nodes, edges, radius = network(design, job)
    masks, inside, count, refills = [], 0, 0, []
    for comp in COMPONENTS:
        x, y, z = (np.asarray(v, float) for v in field_axes(region, comp))
        slab = torch.as_tensor(layers(z, L) if kind == "network4" else np.abs(z) <= L / 2, device=device)
        if kind == "network4":
            m = rods_mask(nodes[edges[:, 0]], nodes[edges[:, 1]], radius, x, y, z, W, device) & slab[None, None, :]
            for q in design.get("refill", ()):  # a removed rod put back at permittivity 1 + f (n^2 - 1), where no rod is
                p0, p1 = rod_ends(nodes, q["mid"], W)
                refills.append((len(masks), (rods_mask(p0[None], p1[None], radius, x, y, z, W, device) & slab[None, None, :] & ~m).cpu().numpy(), float(q["f"])))
        else:  # block: a uniform plate of thickness design["thickness"], for checking this path against theory
            m = torch.as_tensor(np.abs(z - design.get("shift", 0.)) <= design["thickness"] / 2,
                                device=device)[None, None, :].expand(len(x), len(y), -1)
        inside += int(m[:, :, slab].sum())
        count += len(x) * len(y) * int(slab.sum())
        masks.append(m.cpu().numpy())
    del m
    if device == "cuda":
        torch.cuda.empty_cache()
    sha = hashlib.sha256(b"".join(np.packbits(m).tobytes() for m in masks)
                         + b"".join(np.packbits(r).tobytes() + repr(f).encode() for _, r, f in refills)).hexdigest()
    eps = np.ones((*masks[0].shape, 3), np.float64 if c["precision"] == "float64" else np.float32)
    for j, m in enumerate(masks):
        eps[..., j][m] = design["n"] ** 2
    for j, r, f in refills:
        require(r.any() and 0 <= f <= 1, "refill: empty rod or fraction outside [0, 1]")
        eps[..., j][r] = 1 + f * (design["n"] ** 2 - 1)
    return eps, inside / count, sha
