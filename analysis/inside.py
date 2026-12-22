"""Light switched on inside the samples (vacancy_fdtd.dipole rows): how fast the intensity falls with distance from the source,
the density of states at the source, and how long the light stays there, per family and frequency.

    python analysis/inside.py ROWS.json [ROWS.json ...] --out inside.json [--rmin 1.5] [--edge 1.0] [--boot 400]

Per frequency: the decay rate of <ln |E|^2> against distance r on the plane through the source, fitted over
rmin <= r <= W / 2 - edge (lattice constants), as the mean over the sources of the slopes of the single sources, with the
error from resampling the sources; the same after the 1 / r of steady diffusion from a point is taken out (ln of r |E|^2).
The density of states at the source: its mean and its typical value exp<ln> over the sources. From the ring-down record:
the fall of the band energy at the source between the first and the last block, per band.
"""
import argparse, json
import numpy as np

LEVEL, A = 0.5030, 0.5  # vacancy level in a / lambda; lattice constant in micrometres

p = argparse.ArgumentParser()
p.add_argument("rows", nargs="+")
p.add_argument("--out", required=True)
p.add_argument("--rmin", type=float, default=1.5)
p.add_argument("--edge", type=float, default=1.0)
p.add_argument("--boot", type=int, default=400)
o = p.parse_args()
rows = [r for f in o.rows for r in json.load(open(f, encoding="utf-8"))["rows"] if "kind" in r and "profile" in r]
rng = np.random.default_rng(20261220)
out = []
for fam, L in sorted({(r["case"].split("-D")[0], r["L"]) for r in rows}):
    rs = [r for r in rows if r["case"].split("-D")[0] == fam and r["L"] == L]
    x = np.asarray(rs[0]["x"], float)
    ra = np.asarray(rs[0]["profile"]["r_a"], float)
    keep = (ra >= o.rmin) & (ra <= rs[0]["W"] / A / 2 - o.edge)
    P = np.asarray([r["profile"]["ln"] for r in rs], float)[:, :, keep]  # sources x frequencies x radii
    r = ra[keep]
    rc = r - r.mean()
    slope = (P * rc).sum(2) / (rc ** 2).sum()  # per source and frequency
    slope1 = ((P + np.log(r)) * rc).sum(2) / (rc ** 2).sum()
    pick = rng.integers(0, len(rs), (o.boot, len(rs)))
    ld = np.log(np.maximum(np.asarray([q["ldos"] for q in rs], float), 1e-300))
    ring = rs[0]["ring"]
    fall = None
    if len(ring["periods"]) >= 2:
        R = np.asarray([q["ring"]["ln"] for q in rs], float)  # sources x blocks x bands
        fall = dict(x=ring["x"], periods=[ring["periods"][0], ring["periods"][-1]], mean=(R[:, -1] - R[:, 0]).mean(0).tolist(),
                    se=((R[:, -1] - R[:, 0]).std(0, ddof=1) / np.sqrt(len(rs))).tolist(), curve=R.mean(0).tolist(), times=ring["periods"])
    out.append(dict(family=fam, L=L, sources=len(rs), kinds=sorted({q["kind"] for q in rs}), x=x.tolist(), d=(x * .5 - LEVEL).tolist(),
                    r_a=r.tolist(), profile=P.mean(0).tolist(),
                    rate=(-slope.mean(0)).tolist(), rate_se=slope[pick].mean(1).std(0).tolist(),
                    rate1=(-slope1.mean(0)).tolist(), rate1_se=slope1[pick].mean(1).std(0).tolist(),
                    ldos_mean=np.exp(ld).mean(0).tolist(), ldos_typ=np.exp(ld.mean(0)).tolist(), ldos_sd_ln=ld.std(0, ddof=1).tolist(), fall=fall))
    print(f"{fam} L={2 * L}a: {len(rs)} sources ({', '.join(out[-1]['kinds'])}); fit over r = {r[0]:.2f}-{r[-1]:.2f} a ({len(r)} radii)")
    print("   detuning | decay rate 1/a (se) | after 1/r (se) | density of states mean, typical, spread of ln")
    step = max(1, len(x) // 18)
    for j in range(0, len(x), step):
        e = out[-1]
        print(f"   {e['d'][j]:+.5f} | {e['rate'][j]:.3f} ({e['rate_se'][j]:.3f}) | {e['rate1'][j]:+.3f} ({e['rate1_se'][j]:.3f}) | {e['ldos_mean'][j]:.3g}, {e['ldos_typ'][j]:.3g}, {e['ldos_sd_ln'][j]:.2f}")
json.dump(out, open(o.out, "w", encoding="utf-8"))
