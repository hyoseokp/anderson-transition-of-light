"""How much of the transmitted pulse has left by the end of a run, from the time records of the rows.

    python analysis/arrival.py rows.json[:FAMILY] ... [--centre 1.006] [--out arrival.json]

For each family and size: the ensemble-mean T(t) of the Gaussian pulse at `centre`, the part of the energy transmitted
within the run that has arrived by half and by three quarters of it, the decay time of the mean over the last
fifth of the clean record, and the part still to come after the end if that decay continues (T at the end times the
decay time, over the total). The record is clean up to three pulse widths before the end of the run.
"""
import argparse, json, math, numpy as np

p = argparse.ArgumentParser()
p.add_argument("rows", nargs="+"); p.add_argument("--centre", type=float, default=1.006); p.add_argument("--out")
o = p.parse_args()
out = []
for arg in o.rows:
    path, _, fam = arg.partition(":") if not arg[1:3] == ":/" and not arg[1:3] == ":\\" else (arg, "", "")
    if arg[1:3] in (":/", ":\\") and arg.count(":") > 1:
        path, fam = arg.rsplit(":", 1)
    rows = [r for r in json.load(open(path, encoding="utf-8"))["rows"] if r.get("timeres") and (not fam or r["case"] == fam)]
    for case in sorted({r["case"] for r in rows}):
        for L in sorted({r["L"] for r in rows if r["case"] == case}):
            rs = [r for r in rows if r["case"] == case and r["L"] == L]
            recs = [next((c for c in r["timeres"] if abs(c["center"] - o.centre) < 1e-9), None) for r in rs]
            if any(c is None for c in recs):
                continue
            c = recs[0]; n = min(len(c["T"]) for c in recs)
            t = c["t0"] + c["dt"] * np.arange(n); end = c["end"]
            each = np.asarray([np.asarray(c["T"][:n]) for c in recs]); T = each.mean(0)
            sigma = 1 / (2 * math.pi * .0015); stop = end - 3 * sigma
            keep = t <= stop
            cum = np.cumsum(np.clip(T, 0, None)) * c["dt"]; tot = cum[keep][-1]
            at = lambda q: float(cum[np.searchsorted(t, q * end)] / tot)
            a, b = np.searchsorted(t, .8 * stop), np.searchsorted(t, stop) - 1
            seg = T[a:b + 1]
            good = seg > 0
            rate = -np.polyfit(t[a:b + 1][good], np.log(seg[good]), 1)[0] if good.sum() > 3 else float("nan")
            tau = 1 / rate if rate > 0 else float("inf")
            tail = float(np.exp(np.log(seg[good]).mean() - rate * (stop - t[a:b + 1][good].mean())) * tau) if rate > 0 else float("inf")
            # sample by sample: missing part with the ensemble decay time
            cums = np.cumsum(np.clip(each, 0, None), 1) * c["dt"]
            tails = each[:, a:b + 1].mean(1) * math.exp(-rate * (stop - t[a:b + 1].mean())) * tau if rate > 0 else np.full(len(rs), np.inf)
            miss = tails / (cums[:, keep][:, -1] + tails)
            rec = dict(case=case, L=L, n=len(rs), periods=end, mean_T=float(tot), half=at(.5), three_quarters=at(.75), decay_time=float(tau),
                       to_come=float(tail / (tot + tail)), to_come_median=float(np.median(miss)), to_come_max=float(miss.max()),
                       growth=max((r.get("late_growth") or 0) for r in rs))
            out.append(rec)
            print(f"{case} {2 * L:.0f}a n={len(rs)} {end} periods: mean T {tot:.3e}; arrived by half {rec['half']:.3f}, by three quarters {rec['three_quarters']:.3f}; "
                  f"decay time {tau:.0f} ({end / tau:.1f} per run); still to come {100 * rec['to_come']:.1f}% (samples: median {100 * rec['to_come_median']:.1f}%, max {100 * rec['to_come_max']:.1f}%); late growth max {rec['growth']:.3g}")
if o.out:
    json.dump(out, open(o.out, "w"), indent=1)
