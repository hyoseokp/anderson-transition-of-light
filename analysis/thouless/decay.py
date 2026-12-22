"""Energy decay at the source in 35 bands (Hann blocks of 1,000 periods of the mixed-down trace) and the Thouless
number = linewidth (decay rate / 2 pi) x density of states x volume, beside exp<ln g> of the transmission runs."""
import base64, json, sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
S = sys.argv[1]
dos = json.load(open(S + "/thouless/dos.json"))
ph = json.load(open("analysis/phase.json", encoding="utf-8"))
V, BLOCK = 12. ** 3, 1000.
def smooth(fam, x, w=.004):
    d = dos[fam]; xs, y = np.array(d["x"]), np.array(d["dos"]); k = int(round(w / (xs[1] - xs[0])))
    return np.interp(x, xs, np.convolve(y, np.ones(k) / k, "same"))
out = {}
for run, c, key in (("mode2a_1220a", 2.0, "2"), ("mode2b_1220a", 1.0, "1")):
    rows = json.load(open(f"rows/{run.split('_')[0]}.json", encoding="utf-8"))["rows"]
    x = np.array(rows[0]["x"]); rate, drop = [], []
    for r in rows:
        t = r["trace"]; z = np.frombuffer(base64.b64decode(t["data"]), np.complex64).astype(complex)
        tt = t["first"] + t["step"] * np.arange(len(z)); n = int(round(BLOCK / t["step"]))
        cuts = range(int(np.searchsorted(tt, 500)), len(z) - n + 1, n // 2)
        mid = np.array([tt[i + n // 2] for i in cuts])
        E = np.array([[abs((z[i:i + n] * np.hanning(n) * np.exp(-2j * np.pi * (xc - t["x0"]) * tt[i:i + n])).sum()) ** 2 for xc in x] for i in cuts])
        ln = np.log(E); late = mid >= .4 * mid[-1]
        p = np.polyfit(mid[late], ln[late], 1)  # slope per period, one column per band
        rate.append(-p[0]); drop.append((ln[-1] - ln[np.searchsorted(mid, 2000)]) / np.log(10))
    rate, drop = np.array(rate), np.array(drop)  # sources x bands
    D = smooth("MD200", x) if c == 2.0 else (smooth("MD075", x, .008) + smooth("MD125", x, .008)) / 2
    med = np.median(rate, 0); lo, hi = np.percentile(rate, 25, 0), np.percentile(rate, 75, 0)
    th = lambda g: max(g, 0) / (2 * np.pi) * D[i] * V
    lng = np.array(ph["spectra"][key]["24"]["mean"], float)
    print(f"\n{run}  c {c}%  {len(rows)} sources, run {mid[-1]:.0f} periods; resolution of a rate ~ {1/mid[-1]:.1e}/period")
    print("   x     a/lam   DOS   spacing(1e-5)  rate/period median [25,75] (1e-5)   e-fold periods   Thouless median [25,75]    g=exp<ln g>(24a)   drop(decades) median")
    for i in range(0, len(x), 2):
        print(f"  {x[i]:.3f} {x[i]/2:.4f} {D[i]:6.1f} {1e5/(D[i]*V):8.2f}      {med[i]*1e5:7.2f} [{lo[i]*1e5:6.2f},{hi[i]*1e5:6.2f}]   {(1/med[i] if med[i]>0 else np.inf):10.0f}    {th(med[i]):8.3f} [{th(lo[i]):7.3f},{th(hi[i]):7.3f}]   {np.exp(lng[i]):9.4f}   {np.median(drop[:, i]):+.2f}")
    out[key] = dict(x=x.tolist(), dos=D.tolist(), rate=rate.tolist(), g=np.exp(lng).tolist(), lng_se=ph["spectra"][key]["24"]["se"], periods=float(mid[-1]))
json.dump(out, open(S + "/thouless/decay.json", "w"))
