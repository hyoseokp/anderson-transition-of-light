"""Fig. 1(a) renders: a close-up of one removed rod, and a block of 8a with random vacancies.

    python analysis/fig_vacancy3d.py OUTDIR        (the two pictures are in this repository as analysis/records/vacancy_closeup.png and analysis/records/vacancy_block8.png)

closeup.png  A cube of 1.6a of the diamond rod network cut around one removed rod. The rods are one smooth surface
             (zero level of the distance to the nearest rod axis minus the radius), very translucent grey; the
             removed rod is drawn in red where it was. Bar: one lattice constant.
block8.png   A block of 8a, rods as faint lines, removed rods (c = 1%, random) as thin red rods.
"""
import os, sys
import numpy as np
import pyvista as pv

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
GREY, DARK, RED = "#8e96a3", "#1a1a1a", "#cc261f"  # red: removed rods
R = .129  # rod radius in a
FCC = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]]); D = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / 4


def rods_in(lo, hi):
    """Rods (p, q) of the diamond network whose midpoints lie in the box [lo, hi]^3 (lattice units of a)."""
    r = np.arange(np.floor(np.min(lo)) - 1, np.ceil(np.max(hi)) + 1)
    cells = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    P = (cells[:, None] + FCC[None]).reshape(-1, 3)
    p = np.repeat(P, 4, 0); q = p + np.tile(D, (len(P), 1)); m = (p + q) / 2
    k = np.all((m >= lo) & (m <= hi), 1)
    return p[k], q[k]


# --- close-up -------------------------------------------------------------------------------------------------
v0, v1 = np.zeros(3), np.full(3, .25)  # the removed rod (the vacancy of Fig. 1(b), midpoint at 0.125 a on each axis)
c0 = (v0 + v1) / 2; H = .8  # half side of the cube of crystal cut out around the vacancy
p, q = rods_in(c0 - H - .25, c0 + H + .25)
keep = ~(np.all(np.isclose(p, v0), 1) & np.all(np.isclose(q, v1), 1)); p, q = p[keep], q[keep]


def network(p, q, h=.012):
    """The rods as one smooth surface: zero level of (distance to the nearest rod axis - R), cut by the cube."""
    ax1 = np.arange(c0[0] - H - 2 * h, c0[0] + H + 2 * h, h); g = pv.ImageData(dimensions=(len(ax1),) * 3, spacing=(h,) * 3, origin=(ax1[0], ax1[0] - c0[0] + c0[1], ax1[0] - c0[0] + c0[2]))
    X = g.points; d = np.full(len(X), np.inf); seg = q - p; ll = (seg ** 2).sum(1)
    for k in range(len(p)):
        t = np.clip(((X - p[k]) @ seg[k]) / ll[k], 0, 1); d = np.minimum(d, np.linalg.norm(X - p[k] - t[:, None] * seg[k], axis=1))
    box = np.max(np.abs(X - c0), 1) - H
    g.point_data["f"] = np.maximum(d - R, box)
    return g.contour([0.], scalars="f").smooth(n_iter=20)


surf = network(p, q)
pl = pv.Plotter(off_screen=True, window_size=(1600, 1600)); pl.set_background("white"); pl.enable_depth_peeling(30)
pl.add_mesh(surf, color=GREY, opacity=.13, smooth_shading=True, specular=.25, specular_power=20)
pl.add_mesh(pv.Box(tuple(np.ravel([[c - H, c + H] for c in c0]))).extract_feature_edges(), color="#a0a0a0", line_width=6)
gone = pv.Cylinder(center=c0, direction=v1 - v0, radius=R, height=np.linalg.norm(v1 - v0), resolution=60, capping=True)
pl.add_mesh(gone, color=RED, smooth_shading=True, specular=.3, specular_power=20)  # the removed rod, drawn where it was
bar0 = c0 + np.array([-H, -H, -H - .16]); bar1 = bar0 + [1, 0, 0]  # one lattice constant along the bottom front edge
pl.add_mesh(pv.Line(bar0, bar1), color=DARK, line_width=12)
for e in (bar0, bar1):
    pl.add_mesh(pv.Line(e + [0, 0, -.07], e + [0, 0, .07]), color=DARK, line_width=12)
pl.add_point_labels([bar0 + [.5, 0, -.2]], ["a"], font_size=120, text_color=DARK, shape=None, show_points=False, font_family="arial", italic=True, always_visible=True)
pl.enable_parallel_projection()
pl.camera_position = [tuple(c0 + 8 * np.array([.504, -.807, .309])), tuple(c0), (0, 0, 1)]
pl.reset_camera(); pl.camera.zoom(1.2)
pl.screenshot(os.path.join(OUT, "closeup.png")); pl.close()
print("closeup: rods", len(p), "surface points", surf.n_points)

# --- block of 8a with random vacancies -----------------------------------------------------------------------------
n = 8; p8, q8 = rods_in(0, n)
k = np.all((p8 >= -1e-9) & (p8 <= n + 1e-9) & (q8 >= -1e-9) & (q8 <= n + 1e-9), 1); p8, q8 = p8[k], q8[k]
rng = np.random.default_rng(5); gone = rng.choice(len(p8), int(round(.01 * len(p8))), replace=False)
mask = np.ones(len(p8), bool); mask[gone] = False
lines = pv.PolyData(); pts = np.vstack([p8[mask], q8[mask]]); m = mask.sum()
lines = pv.PolyData(pts, lines=np.column_stack([np.full(m, 2), np.arange(m), np.arange(m) + m]).ravel())
pl = pv.Plotter(off_screen=True, window_size=(1200, 1200)); pl.set_background("white"); pl.enable_depth_peeling(20)
pl.add_mesh(lines, color=GREY, opacity=.22, line_width=1.2)
pl.add_mesh(pv.merge([pv.Cylinder(center=(a + b) / 2, direction=b - a, radius=.09, height=np.linalg.norm(b - a), resolution=20) for a, b in zip(p8[gone], q8[gone])]), color=RED, smooth_shading=True)
pl.add_mesh(pv.Box((0, n, 0, n, 0, n)).extract_feature_edges(), color="#9c9c9c", line_width=1.5)
pl.enable_parallel_projection()
pl.camera_position = [tuple(np.full(3, n / 2) + 40 * np.array([.42, -.82, .40])), tuple(np.full(3, n / 2)), (0, 0, 1)]
pl.reset_camera(); pl.camera.zoom(1.05)
pl.screenshot(os.path.join(OUT, "block8.png")); pl.close()
print("block8: rods", len(p8), "removed", len(gone))
