"""Single lines of the field at the source after the pulse (matrix pencil on the mixed-down trace): frequency, decay
rate and amplitude of each, kept only when two fits with different pencil lengths agree."""
import base64, json, sys, time, numpy as np
from numpy.lib.stride_tricks import sliding_window_view
sys.stdout.reconfigure(encoding="utf-8")
S, TOL, ONLY = sys.argv[1], float(sys.argv[2]), (int(sys.argv[3]) if len(sys.argv) > 3 and int(sys.argv[3]) > 0 else None)

def pencil(y, dt, frac, tol):
    N = len(y); L = int(N * frac)
    Y = sliding_window_view(y, L + 1)
    U, s, Vh = np.linalg.svd(Y, full_matrices=False)
    M = int((s > tol * s[0]).sum())
    V = Vh[:M].T  # rows of Y are combinations of (1, z, z^2, ...)
    z = np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:])
    z = z[abs(z) < np.exp(.3 / N)]  # a pole that grows by more than 0.3 e-folds over the record is not a line
    A = z[None, :] ** np.arange(N)[:, None]
    a, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = np.linalg.norm(y - A @ a) / np.linalg.norm(y)
    return np.angle(z) / (2 * np.pi * dt), -np.log(abs(z)) / dt, a, s / s[0], res

out = {}
RUNS = [("mode2a_1220a", "2.0"), ("mode2b_1220a", "1.0")] if len(sys.argv) < 5 else [tuple(v.split(":")) for v in sys.argv[4:]]
TAG = "" if len(sys.argv) < 5 else "_" + "_".join(r for r, _ in RUNS)
for run, c in RUNS:
    rows = json.load(open(f"rows/{run.split('_')[0]}.json", encoding="utf-8"))["rows"]; out[str(c)] = []
    for r in (rows if ONLY is None else rows[:ONLY]):
        t = r["trace"]; z = np.frombuffer(base64.b64decode(t["data"]), np.complex64).astype(complex)
        i0 = int(np.ceil((100 - t["first"]) / t["step"])); z = z[i0:]
        # low-pass to +-0.04 (1/um) and keep every second value
        k = np.arange(-40, 41); h = np.sinc(2 * .04 * t["step"] * k) * np.hamming(81); h /= h.sum()
        y = np.convolve(z, h, "valid")[::2]; dt = 2 * t["step"]; T = dt * len(y); t0 = time.time()
        f1, k1, a1, s1, r1 = pencil(y, dt, 1 / 3, TOL)
        f2, k2, a2, s2, r2 = pencil(y, dt, .45, TOL)
        keep = []
        for j in np.argsort(-abs(a1)):
            if abs(f1[j]) > .03 or abs(a1[j]) < 1e-5 * abs(a1).max(): continue
            m = np.argmin(abs(f2 - f1[j]))
            if abs(f2[m] - f1[j]) < .05 / T and abs(k2[m] - k1[j]) < max(.2 * abs(k1[j]), .1 / T) and abs(abs(a2[m]) / abs(a1[j]) - 1) < .2:
                keep.append((t["x0"] + f1[j], (k1[j] + k2[m]) / 2, abs(k1[j] - k2[m]) / 2, abs(a1[j])))
        keep = np.array(sorted(keep))
        print(f"{r['case']} c {c}%  samples {len(y)}  T {T:.0f} periods  order {len(f1)}/{len(f2)}  residual {r1:.1e}/{r2:.1e}  sv floor {s1[min(len(s1)-1, len(f1)+5)]:.1e}  lines kept {len(keep)} of {(abs(f1) < .03).sum()}  growing {(keep[:,1] < -2*np.maximum(keep[:,2], .02/T)).sum() if len(keep) else 0}  {time.time()-t0:.0f}s", flush=True)
        out[str(c)].append(dict(case=r["case"], T=T, x=keep[:, 0].tolist(), kappa=keep[:, 1].tolist(), dkappa=keep[:, 2].tolist(), amp=keep[:, 3].tolist(), residual=float(r1)))
json.dump(out, open(S + f"/thouless/lines_{TOL:g}{TAG}.json", "w"))
