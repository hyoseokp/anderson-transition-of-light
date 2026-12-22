"""Ensemble-mean time record of the transmitted pulse and its decay rate.

    python analysis/dynamics.py rows.json[:FAMILY] ... [--centre 1.006] [--bins 14] [--out dynamics.json]

For each family and size: <T(t)> of the Gaussian pulse at `centre` on equal steps of time, and the decay rate
-d ln<T>/dt between `bins` equal blocks that run from the peak of <T(t)> to three pulse widths before the end of
the run. The error of each rate is a jackknife over the samples. A constant rate is diffusion through the slab; a
rate that keeps falling is the mark of localization.

"leak" is one rate for the whole record: the slope of ln<T(t)> between the times by which half and 95% of the
transmitted energy have arrived. Times its number of modes, which grows as L^3, it is a Thouless conductance:
"thouless" = ln(leak (L/a)^3), up to a constant that does not depend on L.
"""
import argparse, json, math, numpy as np

p = argparse.ArgumentParser()
p.add_argument("rows", nargs="+"); p.add_argument("--centre", type=float, default=1.006)
p.add_argument("--bins", type=int, default=14); p.add_argument("--out")
o = p.parse_args()


def rates(each, edges):
    """Rate between neighbouring blocks of the mean record, and the block centres (in steps)."""
    T = each.mean(0)
    block = np.asarray([T[a:b].mean() for a, b in zip(edges[:-1], edges[1:])])
    mid = .5 * (edges[:-1] + edges[1:])
    with np.errstate(invalid="ignore", divide="ignore"):
        return -np.diff(np.log(block)) / np.diff(mid), .5 * (mid[:-1] + mid[1:]), block, mid


def leak(each, t, stop):
    T = np.clip(each.mean(0)[:stop], 0, None)
    cum = np.cumsum(T) / T.sum()
    a, b = np.searchsorted(cum, .5), np.searchsorted(cum, .95)
    return -np.polyfit(t[a:b + 1], np.log(np.maximum(T[a:b + 1], 1e-300)), 1)[0]


out = []
for arg in o.rows:
    path, fam = (arg.rsplit(":", 1) if arg.count(":") > (1 if arg[1:3] in (":/", ":\\") else 0) else (arg, ""))
    rows = [r for r in json.load(open(path, encoding="utf-8"))["rows"] if r.get("timeres") and (not fam or r["case"] == fam)]
    for case in sorted({r["case"] for r in rows}):
        for L in sorted({r["L"] for r in rows if r["case"] == case}):
            recs = [next((c for c in r["timeres"] if abs(c["center"] - o.centre) < 1e-9), None)
                    for r in rows if r["case"] == case and r["L"] == L]
            if not recs or any(c is None for c in recs):
                continue
            c = recs[0]; n = min(len(c["T"]) for c in recs)
            t = c["t0"] + c["dt"] * np.arange(n)
            each = np.asarray([c["T"][:n] for c in recs], float)
            stop = np.searchsorted(t, c["end"] - 3 / (2 * math.pi * .0015))
            edges = np.linspace(int(each.mean(0)[:stop].argmax()), stop, o.bins + 1).astype(int)
            g, at, block, mid = rates(each, edges)
            g = g / c["dt"]  # per period
            err = np.full(len(g), np.nan)
            if len(each) > 1:
                jack = np.asarray([rates(np.delete(each, i, 0), edges)[0] for i in range(len(each))]) / c["dt"]
                err = np.sqrt((len(each) - 1) * ((jack - jack.mean(0)) ** 2).mean(0))
            k = leak(each, t, stop)
            kj = np.asarray([leak(np.delete(each, i, 0), t, stop) for i in range(len(each))]) if len(each) > 1 else np.full(1, np.nan)
            kse = float(np.sqrt((len(each) - 1) * kj.var())) if len(each) > 1 else float("nan")
            step = max(1, n // 400)
            rec = dict(case=case, L=L, n=len(recs), periods=c["end"], t=(t[::step]).tolist(), T=each.mean(0)[::step].tolist(),
                       leak=float(k), leak_se=kse, thouless=float(math.log(k * (2 * L) ** 3)) if k > 0 else None,
                       thouless_se=kse / k if k > 0 else None,
                       rate_t=(c["t0"] + c["dt"] * at).tolist(), rate=g.tolist(), rate_se=err.tolist(),
                       block_t=(c["t0"] + c["dt"] * mid).tolist(), block=block.tolist())
            out.append(rec)
            print(f"{case} {2 * L:.0f}a n={len(recs)} {c['end']} periods; leak {1e4 * k:.2f}({1e4 * kse:.2f})e-4, "
                  f"ln(leak L^3) {rec['thouless'] if rec['thouless'] is None else round(rec['thouless'], 2)}({kse / k:.2f}); rate x1e4 per period: "
                  + " ".join(f"{1e4 * a:.2f}({1e4 * b:.2f})" for a, b in zip(g, err)))
if o.out:
    json.dump(out, open(o.out, "w", encoding="utf-8"), indent=1)
