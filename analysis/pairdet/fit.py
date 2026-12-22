"""Two-level fit of the detuning runs. Lines of the pair picked by hand from lines.py (upper, lower; a/lambda,
nearest listed line is used). Model: omega_pm = (eA + eB)/2 +- sqrt(((eA - eB)/2)^2 + J^2). Fit 1: eA free in every
A run, eB free in every B run, eA0 and eB0 shared, J shared. Fit 2: eA = eA0 + kA f, eB = eB0 + kB f."""
import json, sys
import numpy as np
from scipy.optimize import least_squares
L = json.load(open(sys.argv[1]))
pick = dict(PR0=(.509280, .508708), PA1=(.508942, .508550), PA2=(.508847, .508230), PA3=(.508812, .507642),
            PA4=(.508798, .506850), PB1=(.509242, .507872), PB2=(.509230, .506434))
fill = dict(PR0=0, PA1=.0044, PA2=.0087, PA3=.017, PA4=.035, PB1=.0067, PB2=.021)
runs = list(pick)
data = {}
for k, (u, l) in pick.items():
    near = lambda f0: min(L[k], key=lambda q: abs(q["f"] - f0))
    U, D = near(u), near(l)
    data[k] = dict(up=U["f"], lo=D["f"], pA_up=U["shareA"], pA_lo=D["shareA"], s=U["f"] - D["f"])
model = lambda eA, eB, J: ((eA + eB) / 2 + np.sqrt(((eA - eB) / 2) ** 2 + J ** 2), (eA + eB) / 2 - np.sqrt(((eA - eB) / 2) ** 2 + J ** 2))
def levels1(p):
    eA0, eB0, J = p[:3]; free = dict(zip(["PA1", "PA2", "PA3", "PA4", "PB1", "PB2"], p[3:]))
    return {k: (free.get(k, eA0) if k[1] != "B" else eA0, free[k] if k[1] == "B" else eB0) for k in runs}, J
def levels2(p):
    eA0, eB0, J, kA, kB = p
    return {k: (eA0 + (kA * fill[k] if k[1] == "A" else 0), eB0 + (kB * fill[k] if k[1] == "B" else 0)) for k in runs}, J
def res(p, lev):
    E, J = lev(p); r = []
    for k in runs:
        up, lo = model(*E[k], J); r += [data[k]["up"] - up, data[k]["lo"] - lo]
    return np.array(r) * 1e6
out = {}
for name, lev, p0 in (("free", levels1, [.50922, .50879, 1.9e-4, .5088, .5085, .5077, .5069, .5079, .5065]),
                      ("linear", levels2, [.50922, .50879, 1.9e-4, -.08, -.11])):
    fit = least_squares(res, p0, args=(lev,), x_scale=[1e-4] * len(p0))
    J_ = fit.jac / 1e6; dof = len(fit.fun) - len(p0); s2 = (fit.fun ** 2).sum() / max(dof, 1) * 1e-12
    cov = np.linalg.inv(J_.T @ J_) * s2; err = np.sqrt(np.diag(cov))
    E, J = lev(fit.x)
    # jackknife over runs (refit without each run except PR0)
    jk = []
    for drop in runs[1:]:
        keep = [k for k in runs if k != drop]
        def r2(p, keep=keep):
            E2, J2 = lev(p); out_ = []
            for k in keep:
                up, lo = model(*E2[k], J2); out_ += [data[k]["up"] - up, data[k]["lo"] - lo]
            return np.array(out_) * 1e6
        jk.append(abs(least_squares(r2, fit.x, x_scale=[1e-4] * len(p0)).x[2]))
    jk = np.array(jk); n = len(jk); jk_err = np.sqrt((n - 1) / n * ((jk - jk.mean()) ** 2).sum())
    out[name] = dict(params=fit.x.tolist(), err=err.tolist(), rms_res=float(np.sqrt((fit.fun ** 2).mean()) * 1e-6), dof=dof,
                     J=float(abs(fit.x[2])), J_err=float(err[2]), J_jack=float(jk_err),
                     levels={k: [float(E[k][0]), float(E[k][1])] for k in runs})
    print(f"{name}: 2J = {2e4 * abs(fit.x[2]):.3f}e-4 +- {2e4 * err[2]:.3f}e-4 (fit) +- {2e4 * jk_err:.3f}e-4 (jackknife); eA0 {fit.x[0]:.6f} eB0 {fit.x[1]:.6f}"
          f" Delta0 {1e4 * (fit.x[0] - fit.x[1]):.2f}e-4; rms residual {1e6 * np.sqrt((fit.fun ** 2).mean()) * 1e-6:.2f}e-6, dof {dof}"
          + (f"; kA {fit.x[3]:.4f} +- {err[3]:.4f}, kB {fit.x[4]:.4f} +- {err[4]:.4f}" if name == "linear" else ""))
    for k in runs:
        eA, eB = E[k]; D = eA - eB; s = np.hypot(D, 2 * J); pth = (1 + D / s) / 2
        print(f"   {k}: Delta {1e4 * D:+.2f}e-4  split {1e4 * data[k]['s']:.3f}e-4 (model {1e4 * s:.3f})  A share of upper {data[k]['pA_up']:.2f} lower {data[k]['pA_lo']:.2f}"
              f" (model {pth:.2f} / {1 - pth:.2f})  res {1e6 * (data[k]['up'] - model(eA, eB, J)[0]):+.1f} {1e6 * (data[k]['lo'] - model(eA, eB, J)[1]):+.1f} e-6")
for k in runs:  # two-level J from each run's own splitting and shares
    d = data[k]; diff = d["pA_up"] - d["pA_lo"]; print(f"{k}: 2J from shares {1e4 * d['s'] * np.sqrt(max(0, 1 - diff ** 2)):.2f}e-4 (diff {diff:+.2f})")
json.dump(dict(data=data, fill=fill, fits=out), open(sys.argv[2], "w"), indent=1)
