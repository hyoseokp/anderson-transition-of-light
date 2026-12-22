"""Avoided crossing of the resonant pair (pairdet): line frequencies and site-A shares against the detuning."""
import json, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                     "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "pdf.fonttype": 42,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})
INK, MUTED, LOC, CON = "#1a1a1a", "#777777", "#b2182b", "#2166ac"
AB = LinearSegmentedColormap.from_list("ab", [CON, "#b9b9b9", LOC])
d = json.load(open(sys.argv[1])); fit = d["fits"]["free"]; J = fit["J"]; data = d["data"]; lev = fit["levels"]
E = 1e4
fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.75)); fig.subplots_adjust(left=.13, right=.98, bottom=.22, top=.9, wspace=.42)
D = np.linspace(-21e-4, 30e-4, 400); s = np.hypot(D, 2 * J)
a.plot(D * E, D / 2 * E, color=MUTED, lw=.6, ls=(0, (2, 2))); a.plot(D * E, -D / 2 * E, color=MUTED, lw=.6, ls=(0, (2, 2)))
a.plot(D * E, s / 2 * E, color=INK, lw=.8); a.plot(D * E, -s / 2 * E, color=INK, lw=.8)
b.plot(D * E, (1 + D / s) / 2, color=INK, lw=.8); b.plot(D * E, (1 - D / s) / 2, color=INK, lw=.8, ls=(0, (3, 1.5)))
for k, q in data.items():
    eA, eB = lev[k]; Dk, mid = eA - eB, (eA + eB) / 2
    for f, p, mk in ((q["up"], q["pA_up"], "o"), (q["lo"], q["pA_lo"], "s")):
        kw = dict(marker=mk, ms=3.6 if mk == "o" else 3.2, mec=INK, mew=.4, color=AB(p), ls="none", zorder=5)
        a.plot([Dk * E], [(f - mid) * E], **kw); b.plot([Dk * E], [p], **kw)
    if k == "PR0":
        a.annotate("original\nsample", xy=(Dk * E, (q["up"] - mid) * E), xytext=(16, -1.5), fontsize=6, ha="center", va="center",
                   arrowprops=dict(arrowstyle="-", lw=.5, color=MUTED, shrinkA=0, shrinkB=2))
a.set_xlabel(r"detuning $\Delta$ ($10^{-4}$ $a/\lambda$)"); a.set_ylabel(r"$\omega-\bar\omega$ ($10^{-4}$ $a/\lambda$)")
a.set_xlim(-21, 30); a.set_ylim(-16, 16); a.text(.5, .05, rf"$2J={2 * J * E:.2f}\times10^{{-4}}$", transform=a.transAxes, ha="center", va="bottom", fontsize=6.5)
b.set_xlabel(r"detuning $\Delta$ ($10^{-4}$ $a/\lambda$)"); b.set_ylabel("share on site A"); b.set_xlim(-21, 30); b.set_ylim(-.03, 1.03)
b.plot([], [], marker="o", ms=3.6, mfc="white", mec=INK, mew=.5, ls="-", color=INK, lw=.8, label="upper line")
b.plot([], [], marker="s", ms=3.2, mfc="white", mec=INK, mew=.5, ls=(0, (3, 1.5)), color=INK, lw=.8, label="lower line")
b.legend(frameon=False, loc="center right", handlelength=2.2, borderaxespad=.3, fontsize=6)
for ax, t in ((a, "a"), (b, "b")):
    p = ax.get_position(); fig.text(p.x0 - .11, p.y1 + .01, t, fontsize=8.5, fontweight="bold", va="bottom")
os.makedirs(os.path.dirname(sys.argv[2]) or ".", exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(f"{sys.argv[2]}.{ext}", dpi=600 if ext == "pdf" else 300)
print("saved")
