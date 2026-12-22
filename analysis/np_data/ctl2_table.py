"""Radius of the light in the cluster control against the full cube (Fig. 5(b)).

    python analysis/np_data/ctl2_table.py FULL.json CONTROL.json OUT.json

FULL.json: rows of loc16 (full cube of 16a at c = 2%), CONTROL.json: rows of ctl2 (the perfect crystal with only the
vacancies within R of the centre of the mode, `removed` of them; `full_removed` is the number in the full network, which reaches 2a beyond
each face of the cube). Per band, 9,000 periods after the pulse: r.m.s. distance of the light from the source
and participation volume, energy left (log10), and the strongest line of the spectrum with the ninth
strongest value relative to it. Radii in units of a."""
import json, sys, numpy as np

rows = lambda p: json.load(open(p, encoding="utf-8"))["rows"]
full = next(r for r in rows(sys.argv[1]) if r["case"] == "LV200-D0" and r["index"] == 0)
ctl = {r["case"][:4]: r for r in rows(sys.argv[2])}
out = dict(R=[2, 3, 4.5, 6], removed=[15, 35, 130, 293], full_removed=1618, bands={})


def read(v, nb, T=9000):
    b = v["bands"][nb]; t = np.array(v["times"]); lp = np.array(b["ln_power"]); sp = np.array(b["spectrum"]); x = np.array(b["x"])
    return dict(rms=float(np.interp(T, t, b["rms"])), left=float((np.interp(T, t, lp) - lp.max()) / np.log(10)), peak_x=float(x[int(sp.argmax())]),
                pv=float(np.interp(T, t, b["pv"])), second=float(np.sort(sp)[-9] / sp.max()))


for name, nf, nc in (("low", 0, 0), ("centre", 3, 1), ("high", 6, 2)):
    out["bands"][name] = dict(full=read(full["volume"], nf), control=[read(ctl[k]["volume"], nc) for k in ("CK20", "CK30", "CK45", "CK60")])
    print(name, "full cube", round(out["bands"][name]["full"]["rms"], 2), "| R", dict(zip(out["R"], [round(q["rms"], 2) for q in out["bands"][name]["control"]])))
json.dump(out, open(sys.argv[3], "w"), indent=1)
