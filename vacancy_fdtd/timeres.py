"""Time-resolved transmission from dense DFT fields on the exit plane.

TorchFDTD's DFT kernel is exp(+i w t): the free-space arrival phase grows with frequency. The inverse uses
exp(-i w t). Dividing by the incident amplitude of the empty-box run removes the source spectrum, so the
free-space arrival at the exit plane is t = 0 (time in periods of f0, frequency in units of f0).

Diffusion: the late decay rate -d ln T/dt settles to a constant. Localization: in the ensemble average it keeps
falling, close to 1/t (D(t) ~ 1/t). A single sample shows its slowest mode, so judge only averages over samples.
"""
import math

import numpy as np

COMPONENTS = ["Ex", "Ey", "Hx", "Hy"]


def comb(tr, cycles):
    """Frequencies spaced 1/(2 cycles): the inverse transform has period twice the run, so nothing wraps.
    With `span`, that whole interval; without it, only the windows in use (centre +- 4 widths, overlaps merged)."""
    spans = [list(tr["span"])] if "span" in tr else sorted([c - 4 * tr["width"], c + 4 * tr["width"]] for c in tr["centers"])
    merged = []
    for lo, hi in spans:
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return np.concatenate([lo + np.arange(int(round((hi - lo) * 2 * cycles)) + 1) / (2 * cycles) for lo, hi in merged])


def incident(ref, w):
    """Plane-wave amplitude per frequency, from the source polarization Ex of the empty-box run."""
    return (ref[:, :, 0] * w).sum(1) / w.sum()


def flux(f, fields, a, w, center, width, t):
    """Cycle-averaged z flux through the plane for a Gaussian pulse of rms width `width` around `center`."""
    keep = np.abs(f - center) <= 4 * width
    g = np.exp(-.5 * ((f[keep] - center) / width) ** 2) / a[keep]
    e = fields[keep]
    m = (e[:, :, 0] * w) @ e[:, :, 3].conj().T - (e[:, :, 1] * w) @ e[:, :, 2].conj().T
    u = g * np.exp(-2j * math.pi * np.outer(t, f[keep]))
    return .5 * np.real(((u @ m) * u.conj()).sum(1))


def times(tr, cycles):
    """The run, from before the pulse to past its end, sampled at half the pulse width."""
    sigma = 1 / (2 * math.pi * tr["width"])
    return np.arange(-4 * sigma, cycles + 4 * sigma, sigma / 2)


def curves(tr, f, fields, ref, w, cycles):
    """T(t) for each window: transmitted flux over incident pulse energy, so its time integral is the mean T."""
    a, t = incident(ref, w), times(tr, cycles)
    dt = float(t[1] - t[0])
    out = []
    for center in tr["centers"]:
        s0 = flux(f, ref, a, w, center, tr["width"], t)
        s = flux(f, fields, a, w, center, tr["width"], t)
        out.append(dict(center=center, t0=float(t[0]), dt=dt, end=cycles, T=(s / (s0.sum() * dt)).tolist()))
    return out


def spectrum(f, fields, ref, w):
    """Transmission at every frequency of the comb: flux through the exit plane over that of the empty-box run."""
    s = lambda e: np.real(((e[:, :, 0] * e[:, :, 3].conj() - e[:, :, 1] * e[:, :, 2].conj()) * w).sum(1))
    return dict(x=np.asarray(f, float).tolist(), T=(s(fields) / s(ref)).tolist())


def decay(t, T, end, width, floor=1e-9):
    """Decay rate on the clean tail of an (ensemble-mean) T(t), and how it changes with time.

    The tail starts three pulse widths after the peak. It stops three pulse widths before the end of the run
    (the window smears the cut), where T falls to `floor` of the peak (set it above the precision floor), or
    where T turns non-positive. loglog_slope fits ln(rate) against ln(t) over the second half of the tail:
    near 0 for diffusion, toward -1 for localization.
    """
    t, T = np.asarray(t, float), np.asarray(T, float)
    sigma = 1 / (2 * math.pi * width)
    peak = int(np.argmax(T))
    start = int(np.searchsorted(t, t[peak] + 3 * sigma))
    stop = start
    while stop < len(T) and T[stop] > floor * T[peak] and t[stop] < end - 3 * sigma:
        stop += 1
    out = dict(peak_t=float(t[peak]), mean_t=float((t * T).sum() / T.sum()),
               tail_start=float(t[min(start, len(t) - 1)]), tail_periods=float(t[stop - 1] - t[start]) if stop > start else 0.)
    k = max(1, int(round(sigma / (t[1] - t[0]))))
    i = np.arange(start + k, stop - k)
    if len(i) < 8 or t[i[0]] <= 0:
        return dict(out, ok=False, dynamic_range=float(T[peak] / T[max(stop - 1, peak)]))
    rate = -(np.log(T[i + k]) - np.log(T[i - k])) / (t[i + k] - t[i - k])
    q = max(1, len(i) // 4)
    half = slice(len(i) // 2, None)
    good = rate[half] > 0
    slope = (float(np.polyfit(np.log(t[i][half][good]), np.log(rate[half][good]), 1)[0])
             if good.sum() >= 4 else None)
    early, late = float(np.median(rate[:q])), float(np.median(rate[-q:]))
    return dict(out, ok=slope is not None, rate_early=early, rate_late=late,
                ratio=late / early if early > 0 else None, loglog_slope=slope,
                dynamic_range=float(T[peak] / T[stop - 1]),
                t=t[i][::k].round(2).tolist(), rate=rate[::k].round(6).tolist())


def mean_curve(curves_):
    """Average T(t) over samples that share one window and time grid."""
    first = curves_[0]
    for c in curves_:
        if [c[k] for k in ("center", "t0", "dt", "end")] + [len(c["T"])] != \
                [first[k] for k in ("center", "t0", "dt", "end")] + [len(first["T"])]:
            raise ValueError("Time grids differ. Average only runs with the same cycles and window.")
    T = np.mean([c["T"] for c in curves_], axis=0)
    return first["t0"] + first["dt"] * np.arange(len(T)), T, first["end"]
