"""Finite-size scaling fit of the crystal (Methods, Eq. (3)): <ln g> = sum_k b_k u^k, u = b(delta) ln[c/c_c(delta)] (L/16a)^(1/nu).

    python paper/scaling_fit.py

Reads data/scaling_points.csv and prints nu, chi^2 and the critical concentrations."""
import csv
import os

import numpy as np
from scipy.optimize import least_squares

here = os.path.dirname(os.path.abspath(__file__))
P = np.array([[float(v) for v in r.values()] for r in csv.DictReader(open(os.path.join(here, "data", "scaling_points.csv")))])
det, w = np.unique(P[:, 0], return_inverse=True)
c, L, y, s = P[:, 1:].T
n, m = len(det), 4


def residuals(q, full=False):
    u = np.exp(np.r_[0., q[n:2 * n - 1]])[w] * np.log(c / np.exp(q[:n])[w]) * (L / 16) ** np.exp(-q[-1])
    A = np.vander(u, m + 1, increasing=True) / s[:, None]
    b = np.linalg.lstsq(A, y / s, rcond=None)[0]
    return b if full else A @ b - y / s


q = least_squares(residuals, np.r_[np.log(2.12 * (abs(det) * .994) ** .467), np.zeros(n - 1), np.log(1.5)], max_nfev=100).x
print("%d averages, nu = %.2f, chi^2 = %.0f for %d degrees of freedom" % (len(y), np.exp(q[-1]), (residuals(q) ** 2).sum(), len(y) - 2 * n - m - 1))
for d, v in zip(det, np.exp(q[:n])):
    print("delta = %+.1f %%   c_c = %.2f %%" % (d, v))
