"""Beating of localized modes in the 3D dipole records: per source and band, the separate spectral lines and the
oscillation of the cloud radius and of the participation volume after the pulse.

    python analysis/pair/survey.py ROWS.json [ROWS.json ...]"""
import json, sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8")

def beat(t, y, t0=2000.):
    """Strongest oscillation of y(t) after t0 once a straight line is taken out: (period, amplitude, share of the
    variance in that Fourier component and its two neighbours)."""
    m = (t >= t0) & np.isfinite(y); tt, yy = t[m], y[m]
    if len(tt) < 40: return None
    yy = yy - np.polyval(np.polyfit(tt, yy, 1), tt); n = len(yy); F = np.fft.rfft(yy * np.hanning(n)); P = abs(F) ** 2; P[0] = 0
    k = int(P[1:].argmax()) + 1; dt = np.median(np.diff(tt))
    return (n * dt / k, 2 * np.sqrt(2 * P[k]) / (n * .5), float(P[max(k - 1, 1):k + 2].sum() / P.sum()), float(yy.std()))

for path in sys.argv[1:]:
    rows = json.load(open(path, encoding="utf-8")); rows = rows["rows"] if isinstance(rows, dict) else rows
    print("==", path, len(rows), "rows")
    for r in rows:
        v = r["volume"]; t = np.array(v["times"], float)
        for i, b in enumerate(v["bands"]):
            rms, pv, lnp = (np.array(b[q], float) for q in ("rms", "pv", "ln_power")); x = np.array(b["x"]); sp = np.array(b["spectrum"])
            late = t >= 2000; e = lnp[late]; kept = float(np.exp(e[-1] - e[0])) if late.any() else float("nan")
            br, bp = beat(t, rms), beat(t, pv)
            lx = np.array(b.get("line_x", [])); ls = np.array([sp[abs(x - q).argmin()] for q in lx]) if len(lx) else np.array([])
            lines = " ".join(f"{.5 * q:.5f}({s / ls.max():.2f},r{rr:.1f},V{pp:.0f})" for q, s, rr, pp in zip(lx, ls, b.get("line_rms", []), b.get("line_pv", [])))
            if br is None: continue
            print(f"{r['case']}-{r['index']} band {i} {.5 * b['center']:.4f}: energy end/2000 {kept:8.2e} | radius mean {np.nanmean(rms[late]):.2f}a sd {br[3]:.2f}: period {br[0]:6.0f} amp {br[1]:.2f}a share {br[2]:.2f}"
                  f" | volume period {bp[0]:6.0f} share {bp[2]:.2f} | lines {lines}")
