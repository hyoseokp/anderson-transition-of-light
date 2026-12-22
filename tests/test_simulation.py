import base64
import json
import sys
import unittest
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from vacancy_fdtd import beam, dipole, movie, solver, structures, voxels


def torchfdtd_182():
    try:
        import torchfdtd
        return torchfdtd.__version__ == "1.8.2"
    except ImportError:
        return False


class Rods(unittest.TestCase):
    def test_mask_matches_brute_force(self):
        rng = np.random.default_rng(3)
        W, n = 2., 40
        p0 = rng.uniform(-1, 1, (30, 3))
        p1 = p0 + rng.normal(0, .25, (30, 3))
        x = (np.arange(n) + .5) * W / n - W / 2
        z = np.linspace(-1.2, 1.2, 50)
        got = voxels.rods_mask(p0, p1, .08, x, x, z, W).numpy()
        X, Y, Z = np.meshgrid(x, x, z, indexing="ij")
        want = np.zeros(X.shape, bool)
        for a, b in zip(p0, p1):
            d = b - a
            d[:2] -= W * np.round(d[:2] / W)
            rel = np.stack([X - a[0], Y - a[1], Z - a[2]], -1)
            rel[..., :2] -= W * np.round((rel[..., :2] - d[:2] / 2) / W)  # the image nearest to the rod's middle
            t = np.clip(rel @ d / (d @ d), 0, 1)
            want |= ((rel - t[..., None] * d) ** 2).sum(-1) <= .08 ** 2
        self.assertEqual(int((got != want).sum()), 0)


class Jitter(unittest.TestCase):
    def test_nodes_move_and_volume_stays(self):
        case = dict(lattice="diamond", fill=.28, a=.5)
        job = dict(L=1, W=1, seed=3)
        nodes, edges, r, _ = structures.sample(case, job)
        moved, same, r2, info = structures.sample(dict(case, jitter=.1), job)
        self.assertTrue(np.array_equal(edges, same))
        self.assertAlmostEqual(np.sqrt(((moved - nodes) ** 2).sum(1).mean()), .05, delta=.004)  # 0.1 a
        self.assertNotEqual(structures._key(case, dict(job, W=1)), structures._key(dict(case, jitter=.1), dict(job, W=1)))
        x = (np.arange(40) + .5) / 40 - .5
        fill = [float(voxels.rods_mask(p[edges[:, 0]], p[edges[:, 1]], q, x, x, x, 1.).float().mean()) for p, q in ((nodes, r), (moved, r2))]
        self.assertAlmostEqual(fill[0], .28, delta=.02)
        self.assertAlmostEqual(fill[1], fill[0], delta=.02)
        self.assertAlmostEqual(info["radius_over_a"], r2 / .5)

    def test_rods_removed_and_volume_stays(self):
        case = dict(lattice="diamond", fill=.28, a=.5)
        job = dict(L=2, W=2, seed=3)
        nodes, edges, r, _ = structures.sample(case, job)
        same, kept, r2, info = structures.sample(dict(case, vacancy=.05), job)
        self.assertTrue(np.array_equal(nodes, same))
        self.assertEqual(len(kept), len(edges) - round(.05 * len(edges)))
        self.assertTrue({tuple(e) for e in kept} < {tuple(e) for e in edges})
        self.assertNotEqual(structures._key(case, dict(job, W=2)), structures._key(dict(case, vacancy=.05), dict(job, W=2)))
        self.assertAlmostEqual(r2 / r, 1 / np.sqrt(.95), delta=.01)
        self.assertEqual(info["vacancy"], .05)
        _, fewer, r3, _ = structures.sample(dict(case, vacancy_nodes=.05), job)
        gone = set(edges.ravel()) - set(fewer.ravel())
        self.assertEqual(len(gone), round(.05 * len(nodes)))
        self.assertFalse(np.isin(fewer, list(gone)).any())
        self.assertGreater(r3, r2)

    def test_only_the_removed_rods_near_a_point_stay_removed(self):
        case = dict(lattice="diamond", fill=.28, a=.5)
        job = dict(L=2, W=2, seed=3)
        nodes, every, _, _ = structures.sample(case, job)
        _, full, r, _ = structures.sample(dict(case, vacancy=.05), job)
        within = dict(centre_a=[.3, 1.7, .2], radius_a=1.6)  # the ball reaches across a periodic side
        same, part, r2, info = structures.sample(dict(case, vacancy=.05, vacancy_within=within), job)
        self.assertTrue(np.array_equal(nodes, same))
        self.assertEqual(r2, r)  # rods as thick as in the full sample
        d = nodes[every[:, 1]] - nodes[every[:, 0]]
        d[:, :2] -= 2 * np.round(d[:, :2] / 2)
        off = nodes[every[:, 0]] + d / 2 - .5 * np.array(within["centre_a"])
        off[:, :2] -= 2 * np.round(off[:, :2] / 2)
        near = {tuple(e) for e, v in zip(every, np.linalg.norm(off, axis=1)) if v <= .8}
        gone, here = ({tuple(e) for e in every} - {tuple(e) for e in q} for q in (full, part))
        self.assertEqual(here, gone & near)
        self.assertGreater(len(here), 3)
        self.assertLess(len(here), len(gone) / 4)
        self.assertEqual(info["vacancy_within"], within)
        self.assertNotEqual(structures._key(dict(case, vacancy=.05), dict(job, W=2)),
                            structures._key(dict(case, vacancy=.05, vacancy_within=within), dict(job, W=2)))


class SlabLayers(unittest.TestCase):
    def test_same_layers_at_every_domain_height(self):
        try:
            import torchfdtd as tf
            from torchfdtd.solver import field_axes
        except ImportError:
            self.skipTest("torchfdtd unavailable")
        faces = {a + "_" + s: tf.BoundaryFace(kind="periodic") for a in "xy" for s in ("min", "max")}
        for L in (4, 6, 8, 12):
            for gap, pml in ((1, 24), (1, 48), (2, 48), (3, 48)):
                region = tf.Region(dimension="3d", size=(L, L, L + 2 * (gap + pml / 40)), mesh=1 / 40, steps=10,
                                   backend="cpu", precision="float32", material_sampling="yee", pml_cells=pml,
                                   boundaries=tf.Boundaries(**faces))
                for comp, first in (("Ex", -L / 2), ("Ey", -L / 2), ("Ez", -L / 2 + .0125)):
                    z = np.asarray(field_axes(region, comp)[2], float)
                    inside = z[voxels.layers(z, L)]
                    self.assertEqual(len(inside), 40 * L, (L, gap, pml, comp))
                    self.assertAlmostEqual(inside[0], first, places=9, msg=str((L, gap, pml, comp)))


@unittest.skipUnless(torchfdtd_182(), "needs torchfdtd 1.8.2")
class ShortReference(unittest.TestCase):
    def test_same_as_full_reference(self):
        base = dict(device="cpu", precision="float64", ppw=24, pml=12, bins=11, band=[.8, 1.2],
                    source={"pulse": "broadband", "time_definition": "wavelength", "wavelength_start": .7, "wavelength_stop": 1.6})
        design, job = dict(generator="block", n=1.5, thickness=.25), dict(id="b", L=1, W=1, seed=1, variant="base")
        out = []
        for extra in (dict(cycles=40), dict(cycles={"1": 40}, reference_cycles=15)):
            solver._EMPTY.clear()
            arm = solver.solve({**base, **extra}, design, job, single=True)["arms"][0]
            out.append(np.asarray(arm["T"] + arm["R"]))
        solver._EMPTY.clear()
        self.assertLess(abs(out[0] - out[1]).max(), 1e-6)

    def test_time_record_same_as_full_reference(self):
        base = dict(device="cpu", precision="float64", ppw=24, pml=12, bins=11, band=[.8, 1.2],
                    source={"pulse": "broadband", "time_definition": "wavelength", "wavelength_start": .7, "wavelength_stop": 1.6},
                    timeres=dict(width=.03, centers=[1.]))
        design, job = dict(generator="block", n=1.5, thickness=.25), dict(id="b", L=1, W=1, seed=1, variant="base")
        out = []
        for extra in (dict(cycles=40), dict(cycles={"1": 40}, reference_cycles=15)):
            solver._EMPTY.clear()
            arm = solver.solve({**base, **extra}, design, job, single=True)["arms"][0]
            out.append(np.asarray(arm["timeres"][0]["T"]))
        solver._EMPTY.clear()
        self.assertGreater(out[0].max(), 0)
        self.assertLess(abs(out[0] - out[1]).max(), 1e-5 * out[0].max())

    def test_fine_spectrum_agrees_with_the_flux_record(self):
        c = dict(device="cpu", precision="float64", ppw=24, pml=12, bins=11, band=[.8, 1.2], cycles={"1": 40}, reference_cycles=15,
                 source={"pulse": "broadband", "time_definition": "wavelength", "wavelength_start": .7, "wavelength_stop": 1.6},
                 timeres=dict(width=.03, centers=[1.]))
        solver._EMPTY.clear()
        arm = solver.solve(c, dict(generator="block", n=1.5, thickness=.25), dict(id="b", L=1, W=1, seed=1, variant="base"), single=True)["arms"][0]
        solver._EMPTY.clear()
        x = np.linspace(.8, 1.2, 11)
        fine = np.interp(x[3:8], arm["fine"]["x"], arm["fine"]["T"])
        self.assertLess(abs(fine - np.asarray(arm["T"])[3:8]).max(), 2e-3)

    def test_wider_vacuum_gap_gives_the_same_plate(self):
        base = dict(device="cpu", precision="float64", ppw=24, pml=12, bins=11, band=[.8, 1.2], cycles=40,
                    source={"pulse": "broadband", "time_definition": "wavelength", "wavelength_start": .7, "wavelength_stop": 1.6})
        design, job = dict(generator="block", n=1.5, thickness=.25), dict(id="b", L=1, W=1, seed=1, variant="base")
        self.assertEqual(solver.parameters({**base, "gap": 2}, job)["shape"][2] - solver.parameters(base, job)["shape"][2], 48)
        out = []
        for extra in ({}, dict(gap=2)):
            solver._EMPTY.clear()
            arm = solver.solve({**base, **extra}, design, job, single=True)["arms"][0]
            out.append(np.asarray(arm["T"]))
        solver._EMPTY.clear()
        self.assertLess(abs(out[0] - out[1]).max(), 2e-3)
        self.assertGreater(abs(out[0] - out[1]).max(), 0)

    def test_spectra_summed_every_fourth_step(self):
        base = dict(device="cpu", precision="float64", ppw=24, pml=12, bins=11, band=[.8, 1.2], cycles=40,
                    source={"pulse": "broadband", "time_definition": "wavelength", "wavelength_start": .7, "wavelength_stop": 1.6})
        design, job = dict(generator="block", n=1.5, thickness=.25), dict(id="b", L=1, W=1, seed=1, variant="base")
        out = []
        for extra in ({}, dict(monitor_downsample=4)):
            solver._EMPTY.clear()
            arm = solver.solve({**base, **extra}, design, job, single=True)["arms"][0]
            out.append(np.asarray(arm["T"] + arm["R"]))
        solver._EMPTY.clear()
        self.assertLess(abs(out[0] - out[1]).max(), 1e-6)


@unittest.skipUnless(torchfdtd_182(), "needs torchfdtd 1.8.2")
class Dipole(unittest.TestCase):
    CFG = dict(device="cpu", precision="float64", ppw=16, pml=10, bins=9, band=[.8, 1.05], cycles=400, reference_cycles=60,
               z_pml={"alpha": .3, "sigma_scale": 2},
               source={"pulse": "broadband", "time_definition": "wavelength", "wavelength_start": .7, "wavelength_stop": 1.6})

    def test_vacuum_and_energy(self):
        import torchfdtd as tf
        vac = dipole.vacuum(tf, self.CFG)
        x = solver.frequency_axis(self.CFG)
        # Free space: the density of states grows as frequency squared, and a closed box of planes returns the work.
        self.assertLess(np.ptp(vac["ldos"] / x ** 2) / np.mean(vac["ldos"] / x ** 2), .01)
        self.assertLess(np.ptp(vac["flux_per_work"]) / abs(np.mean(vac["flux_per_work"])), .01)
        # A plate (n 1.5) in a periodic box narrower than the wavelength, with no bound mode in the pulse band: the flux
        # through the two faces equals the work for a dipole in the solid and for one in the air.
        design = dict(generator="block", n=1.5, thickness=.5, a=.1,
                      dipole=dict(depth=.4, map_downsample=1, block=20, ring_step=.05, map_x=[.9]))
        seen = set()
        for i in range(12):
            row = dipole.solve(self.CFG, design, dict(id="b", L=1, W=.375, seed=7, variant="base", index=i))
            # The saved field plane is brightest at the dipole, and the saved solid is the plate.
            m = row["map"]
            img = np.frombuffer(base64.b64decode(m["data"][0]), np.uint8).reshape(m["x_um"][2], m["z_um"][2])
            for n, axis, v in zip(np.unravel_index(img.argmax(), img.shape), (m["x_um"], m["z_um"]), row["position"][::2]):
                self.assertLess(abs(axis[0] + n * axis[1] - v), .07)
            solid = m["solid"]
            bits = np.unpackbits(np.frombuffer(base64.b64decode(solid["bits"]), np.uint8))
            self.assertLess(abs(bits[:solid["x_um"][2] * solid["z_um"][2]].mean() - .5), .1)
            if row["component"] == "Ez":  # in phase across the lattice, it radiates nothing
                self.assertLess(max(row["ldos"]), .01)
                continue
            self.assertEqual(row["eps"], 2.25 if row["kind"] == "solid" else 1.)
            self.assertLess(abs(np.asarray(row["leak"]) - 1).max(), .02)
            seen.add(row["kind"])
        self.assertEqual(seen, {"solid", "air"})

    def test_source_at_a_given_point(self):
        import torchfdtd as tf
        region = tf.Region(dimension="3d", size=(1., 1., 1.), mesh=1 / 16, steps=10, backend="cpu", precision="float64",
                           material_sampling="yee", courant_factor=.95, pml_cells=4)
        at = [[.11, -.07, .04], [-.2, .13, .3]]
        for index in (0, 1):
            comp, i, pos, kind = dipole.place(None, region, dict(seed=5, index=index), dict(site="vacancy", at_um=at))
            again = dipole.place(None, region, dict(seed=5, index=index), dict(site="vacancy", at_um=at))
            self.assertEqual((comp, i, pos, kind), again)
            self.assertEqual(kind, "vacancy")
            self.assertLessEqual(max(abs(np.array(pos) - at[index])), 1 / 32 + 1e-9)

    def test_thinned_trace_keeps_a_line(self):
        # A decaying line 0.004 / um above the mixing frequency, beside a strong one far away: the thinned trace
        # gives back the detuning and the decay rate of the first.
        import base64
        dt = 1e-6 / dipole.C / 70
        t = np.arange(140000) * dt
        periods = t * dipole.C * 1e6
        y = np.cos(2 * np.pi * 1.004 * periods) * np.exp(-periods / 800) + 5 * np.cos(2 * np.pi * 1.2 * periods)
        m = dipole.mixed(y, t, 1., 5)
        z = np.frombuffer(base64.b64decode(m["data"]), np.complex64)
        tp = m["first"] + m["step"] * np.arange(len(z))
        self.assertAlmostEqual(m["step"], 5, places=6)
        fit = np.polyfit(tp[20:300], np.log(abs(z[20:300])), 1)
        self.assertAlmostEqual(fit[0], -1 / 800, delta=2e-5)
        turn = np.polyfit(tp[20:300], np.unwrap(np.angle(z[20:300])), 1)[0] / (2 * np.pi)
        self.assertAlmostEqual(turn, .004, delta=2e-5)

    def test_plane_record_of_a_still_packet(self):
        # A packet exp(-r^2 / s^2) in intensity that keeps its shape, off-centre and across the periodic side, with one
        # sharp line: the rms distance is s at all times, half of the mean square on each axis, the rings fall as
        # r^2 / s^2, the power peaks with the pulse, and the line is the first one picked.
        from vacancy_fdtd import movie
        from vacancy_fdtd.beam import comb
        W, L, a, s0, at = 8., 6., .5, .6, (3.6, 0., -.4)
        u, v = np.arange(-4, 4, .1) + .05, np.arange(-3, 3, .1) + .05
        U, V = np.meshgrid(u, v)
        k = dict(bands=[[1., .002]], times=[[-100, 101, 50]], keep=[0, 100], lines=2, ring_step=.5)
        f = comb(k["bands"], 2000)
        dx = U - at[0]
        dx -= W * np.round(dx / W)
        A = np.exp(-(dx ** 2 + (V - at[2]) ** 2) / (2 * s0 ** 2)).ravel()
        F = np.zeros((len(f), A.size, 3), np.complex64)
        F[:, :, 0] = A
        F[len(f) // 2 + 6] *= 30
        shuffle = np.random.default_rng(0).permutation(A.size)
        m = dict(components=["Ex", "Ey", "Ez"], frequency_hz=(f * dipole.C * 1e6).tolist(), fields=F[:, shuffle],
                 points_um=np.stack([U.ravel(), np.zeros(A.size), V.ravel()], 1)[shuffle])
        out = movie.record(m, "y", k, W, L, a, at)
        b = out["bands"][0]
        self.assertEqual(out["axes"], "xz")
        self.assertTrue(np.allclose(b["rms"], s0 / a, rtol=.01))
        self.assertTrue(np.allclose(b["var"], (s0 / a) ** 2 / 2, rtol=.02))
        edge = lambda n: np.exp(-(n * .5 * a / s0) ** 2)  # ring n spans n/2 to (n + 1)/2 lattice constants
        fall = np.log((edge(1) - edge(2)) / 3) - np.log((edge(5) - edge(6)) / 11)
        self.assertAlmostEqual(b["ring"][2][1] - b["ring"][2][5], fall, delta=.05)
        self.assertAlmostEqual(b["steady"][1] - b["steady"][5], fall, delta=.05)
        self.assertGreater(b["ln_power"][2], b["ln_power"][0] + .5)
        self.assertAlmostEqual(b["line_x"][0], f[len(f) // 2 + 6], places=6)
        self.assertEqual(out["kept"], [0., 100.])
        env = movie.unpack(b["env"], np.uint8, (2, len(v), len(u)))
        iv, iu = np.unravel_index(env[0].argmax(), env[0].shape)
        self.assertAlmostEqual(u[iu], at[0], delta=.06)
        self.assertAlmostEqual(v[iv], at[2], delta=.06)

    def test_volume_record_of_a_still_packet(self):
        # A ball exp(-r^2 / s^2) in intensity around a source near the periodic side, as a pulse at mid-run with fields
        # small enough for squared intensities to leave single precision: rms distance sqrt(3/2) s in three
        # dimensions, participation volume (2 pi)^(3/2) s^3, the brightest voxel of the stored volume at the source,
        # and every line of the comb at full weight (the weight sin^2 is one at mid-run; it would be zero at the start).
        from vacancy_fdtd import movie
        from vacancy_fdtd.beam import comb
        W, L, a, s0, at = 6., 6., .5, .7, (2.7, -2.5, .3)
        x, ys, z = np.arange(-3, 3, .2) + .1, np.arange(-3, 3, .2) + .1, np.arange(-3, 3, .2) + .1
        k = dict(bands=[[1., .002]], times=[[450, 551, 50]], keep=[500], lines=1, decades=5)
        f = comb(k["bands"], 1000)
        X, Z = np.meshgrid(x, z)
        planes, rng = [], np.random.default_rng(0)
        for y in ys:
            d = [X - at[0], y - at[1], Z - at[2]]
            r2 = (d[0] - W * np.round(d[0] / W)) ** 2 + (d[1] - W * np.round(d[1] / W)) ** 2 + d[2] ** 2
            F = np.zeros((len(f), X.size, 3), np.complex64)
            F[:, :, 1] = 1e-16 * np.exp(-r2 / (2 * s0 ** 2)).ravel() * np.exp(2j * np.pi * f * 500)[:, None]
            shuffle = rng.permutation(X.size)
            planes.append(dict(components=["Ex", "Ey", "Ez"], frequency_hz=(f * dipole.C * 1e6).tolist(), fields=F[:, shuffle],
                               points_um=np.stack([X.ravel(), np.full(X.size, y), Z.ravel()], 1)[shuffle]))
        out = movie.volume(planes, ys, k, W, L, a, at)
        b = out["bands"][0]
        self.assertTrue(np.allclose(b["rms"], np.sqrt(1.5) * s0 / a, rtol=.01))
        self.assertTrue(np.allclose(b["pv"], (2 * np.pi) ** 1.5 * (s0 / a) ** 3, rtol=.02))
        env = movie.unpack(b["env"], np.uint8, [1] + out["shape"])[0]
        iy, iz, ix = np.unravel_index(env.argmax(), env.shape)
        self.assertAlmostEqual(ys[iy], at[1], delta=.11)
        self.assertAlmostEqual(z[iz], at[2], delta=.11)
        self.assertAlmostEqual(x[ix], at[0], delta=.11)
        self.assertTrue(np.allclose(np.diff(b["x"]), 1 / 2000) and len(f) - 6 <= len(b["x"]) <= len(f) - 4)
        self.assertTrue(np.allclose(b["spectrum"], b["spectrum"][0], rtol=1e-3))
        self.assertAlmostEqual(b["line_pv"][0], (2 * np.pi) ** 1.5 * (s0 / a) ** 3, delta=.5)
        self.assertAlmostEqual(b["line_rms"][0], np.sqrt(1.5) * s0 / a, delta=.02)
        early = movie.hann(np.ones((9, 2), np.complex64))
        self.assertTrue(np.allclose(early, 0))  # a pulse at the start of the record carries no weight


class Beam(unittest.TestCase):
    def test_ring_expands_at_light_speed_in_an_empty_box(self):
        cfg = dict(Dipole.CFG, precision="float32", ppw=12, cycles=12)
        design = dict(generator="block", n=1., thickness=.5, a=1., dipole=dict(beam=dict(bands=[[1., .12]], downsample=2)))
        row = beam.solve(cfg, design, dict(id="v", L=1, W=16, seed=7, variant="base", index=0))
        b, = row["beam"]
        self.assertEqual(len(b["radius_a"]), len(b["ln_power"]))
        # The pulse leaves the source as a shell: on the plane a distance z away it is a ring of radius R with
        # R^2 + z^2 = (c t)^2, once the pulse (1.3 periods rms) has passed and well before the run ends (12 periods)
        # or the ring meets its periodic images (R near W / 2).
        R = np.asarray(b["radius_a"])
        speed = np.diff(np.hypot(R, 1 + .30 + beam.GAP)) / b["dt"]
        t = b["t0"] + b["dt"] * np.arange(len(R))
        clear = (t[:-1] > 7) & (t[1:] < 9.5)
        self.assertGreaterEqual(clear.sum(), 3)
        self.assertLess(abs(speed[clear] - 1).max(), .08)


if __name__ == "__main__":
    unittest.main()
