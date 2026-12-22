"""Figures of the paper (180 mm wide).

    python analysis/figs_np.py OUTDIR [1 2 3 4 5] [--c075] [--c100] [--c200] [--compare] [--supp] [--png]

fig1  system: structure, one vacancy (intensity against distance, map on a plane), density of states at 1% and <ln g> of the
      16a cubes over the whole recorded range
fig2  transition: <ln g> in the bins around the vacancy level at 0.9%, <ln g> against size, <ln g> against concentration
      with the density in units of the decay length on the upper scale, scaling collapse
fig3  mobility edges: spectra for the sizes at 1% and 2%, map of the size dependence with the edges, Thouless number
fig4  light from one source in three dimensions: renderings, energy left, radius, size comparison
fig5  cluster control: one line of a localized mode in the full cube with the spheres of the control, radius against the
      number of vacancies kept
Inputs are the files named in PATHS (relative to the repository)."""
import json, os, sys, zlib, base64, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); WHICH = [a for a in sys.argv[2:] if a.isdigit()] or ([] if {"--compare", "--c200", "--c100", "--supp", "--c075"} & set(sys.argv) else list("12345")); PNG = "--png" in sys.argv
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); A = .5  # um per lattice constant
PATHS = dict(fit="analysis/fits/main.json", spectral="analysis/spectral.json", phase="analysis/phase.json", edges="analysis/edges.json", wide="analysis/wide.json",
             vacancy="analysis/vacancy_profile.json", closeup="analysis/records/vacancy_closeup.png", block8="analysis/records/vacancy_block8.png", bands="analysis/np_data/bands.json",
             dos="analysis/np_data/dos.json", rows3d="analysis/records/fig4_rows.json", early="analysis/records/fig4_early_rows.json", rows3d_c200="rows/loc16b.json", half="analysis/half_radius.json", linesum="analysis/thouless/linesum.json",
             decay="analysis/thouless/decay.json", spacing="analysis/thouless/spacing.json", ctl="analysis/np_data/ctl2_table.json",
             vacmap="analysis/records/fig1_rows.json", rows_sharp="analysis/records/fig5_rows.json", ctlcfg="specs/ctl2.json",
             onsite2="analysis/np_data/onsite_mode2a.json", onsite1="analysis/np_data/onsite_mode2b.json")
CC = (1.1, .1)  # critical concentration and its uncertainty in %, from the fit and the crossings of all pairs of sizes (crossings.py)
SHOW = ("LC125-D2", 0)  # case and source of the renderings (c = 1.25%)
load = lambda k: json.load(open(os.path.join(ROOT, PATHS[k]), encoding="utf-8"))
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                     "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "pdf.fonttype": 42,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "axes.unicode_minus": True})
INK, MUTED, LOC, CON = "#1a1a1a", "#777777", "#b2182b", "#2166ac"
SIZE = {8: "#a6dbc7", 12: "#55b39a", 16: "#1f8a70", 24: "#0b5345"}; MARK = {8: "o", 12: "s", 16: "^", 24: "D"}
RAMP = LinearSegmentedColormap.from_list("conc", ["#c9c6e3", "#7d6bb3", "#3f007d"])
DIV = LinearSegmentedColormap.from_list("div", ["#b2182b", "#e58268", "#e4e4e4", "#6ba6cf", "#2166ac"]); DIV.set_bad("white")
COND = LinearSegmentedColormap.from_list("cond", ["#ffffff", "#d9efe6", "#a6dbc7", "#55b39a", "#1f8a70", "#0b5345"])
GAP = (.4344, .5706)  # complete gap of the perfect crystal, a/lambda
W, LEVEL = 7.087, .503
MAIN = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7, "xtick.major.size": 3, "ytick.major.size": 3}  # Figs. 1-4
LNG = r"$\langle\ln g\rangle$"


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", dpi=600)
    if PNG:
        fig.savefig(f"{OUT}/{name}.png", dpi=300)
    plt.close(fig); print("saved", name)


def inch(fig, x, y, w, h):
    """Axes at x, y (lower left corner) of width w and height h, all in inches."""
    fw, fh = fig.get_size_inches(); return fig.add_axes([x / fw, y / fh, w / fw, h / fh])


def tag(fig, ax, s, dx=.052, dy=.006, size=8.5):
    b = ax.get_position(); fig.text(b.x0 - dx, b.y1 + dy, s, fontsize=size, fontweight="bold", va="bottom", ha="left", color=INK)


def zero(ax, y=0):
    ax.axhline(y, color=MUTED, lw=.5, ls=(0, (2, 2)), zorder=1)


def decay_length():
    q = load("vacancy")["DV1-D0"]; r, I = np.asarray(q["r"]), np.asarray(q["I"]); k = (r >= .5) & (I > 0); p = np.polyfit(r[k], np.log(I[k]), 1)
    return -2 / p[0], p


def unpack(s, dtype, shape):
    return np.frombuffer(zlib.decompress(base64.b64decode(s)), dtype).reshape(shape)


def gap_lines(ax):
    for v in GAP:
        ax.axvline(v, color=INK, lw=.6, ls=(0, (3, 2)), zorder=5)


def fig1():
    h0, Y, Y2 = 1.30, .40, 2.20; H = Y2 + h0 + .13; X1, X2, w1, w2 = 2.84, 5.12, 1.72, 1.30; fig = plt.figure(figsize=(W, H))  # a over the full height; b and c, d in two rows
    # a: a block of 8a at c = 1%, removed rods in red; inset: one removed rod in the translucent network (fig_vacancy3d.py)
    def crop(im):  # trim the white margin of a render
        y, x = np.where((im[..., :3] < .985).any(-1)); return im[max(y.min() - 4, 0):y.max() + 5, max(x.min() - 4, 0):x.max() + 5]
    a = inch(fig, .02, 1.25, 2.20, H - 1.25 - .08); a.set_axis_off(); a.imshow(crop(plt.imread(os.path.join(ROOT, PATHS["block8"]))))
    fig.text(.06 / W, .98 / H, r"$8a$, $c=1\%$", ha="left", va="bottom", fontsize=8, color=INK)
    im = crop(plt.imread(os.path.join(ROOT, PATHS["closeup"]))).copy(); im[1462:, 289:384] = 1  # the letter of the render is too small in print
    a = inch(fig, 1.04, .05, 1.16, 1.16); a.set_axis_off(); a.imshow(im); a.text(269, 1475, "$a$", ha="center", va="top", fontsize=8, color=INK, clip_on=False)
    fig.text(.02 / W, (Y2 + h0) / H, "a", fontsize=9.5, fontweight="bold", va="bottom", color=INK)
    # b: one vacancy, intensity against distance; inset: the intensity on the plane through the vacancy
    v = load("vacancy"); ax = inch(fig, X1, Y2, w1, h0)
    for key, mk, lab in (("DV1-D0", dict(marker="o", mfc=INK, mec="white", mew=.4, ms=4.2), r"cell $a/20$"), ("DV1m-D0", dict(marker="s", mfc="white", mec=INK, mew=.8, ms=3.6), r"cell $a/28$")):
        r, I = np.asarray(v[key]["r"]), np.asarray(v[key]["I"]); ax.semilogy(r, I, ls="none", color=INK, label=lab, **mk)
    r = np.linspace(.4, 2.95, 50); xi, pf = decay_length(); ax.semilogy(r, np.exp(np.polyval(pf, r)), color=MUTED, lw=1.0, zorder=0, label=rf"$e^{{-2r/\xi}}$, $\xi={xi:.2f}\,a$"); print("fig1: decay length", round(xi, 3))
    ax.set_xlabel("distance from the vacancy $r/a$"); ax.set_ylabel("intensity (arb. units)"); ax.set_xlim(0, 3.05); ax.set_ylim(5e-8, 3); ax.set_yticks([1e-6, 1e-4, 1e-2, 1]); ax.minorticks_off()
    ax.legend(frameon=False, loc="lower left", handlelength=1.2, borderaxespad=.5, handletextpad=.4, labelspacing=.3)
    q = next(x for x in json.load(open(os.path.join(ROOT, PATHS["vacmap"]), encoding="utf-8"))["rows"] if x["case"] == "DV1-D0")
    xm, zm = np.array(q["x_um"]) / A, np.array(q["z_um"]) / A; b = next(x for x in q["movie"] if abs(x["center"] * A - v["DV1-D0"]["band"]) < 1e-6)
    lg = (unpack(b["env"], np.uint8, (-1, len(zm), len(xm)))[-1] / 255. - 1) * q["decades"]; lg = lg - lg.max(); half = 2.  # the last frame, z by x; the slab is 6a thick
    kx, kz = abs(xm) <= half, abs(zm) <= half; dx = xm[1] - xm[0]
    ins = inch(fig, X2, Y2, h0, h0); im = ins.imshow(np.clip(lg[kz][:, kx], -8, 0), origin="lower", cmap="magma", vmin=-8, vmax=0, interpolation="nearest",
                                                                      extent=[xm[kx][0] - dx / 2, xm[kx][-1] + dx / 2, zm[kz][0] - dx / 2, zm[kz][-1] + dx / 2])
    ins.set_xticks([]); ins.set_yticks([]); s0 = np.array(q["source"]) / A; ins.plot([s0[0]], [s0[2]], marker="o", ms=8, mfc="none", mec="white", mew=.9)
    ins.plot([-1.75, -.75], [-1.7, -1.7], color="white", lw=1.3, solid_capstyle="butt"); ins.text(-1.25, -1.63, "$a$", color="white", ha="center", va="bottom", fontsize=8)
    cax = inch(fig, X2 + h0 + .05, Y2, .07, h0); cb = fig.colorbar(im, cax=cax, ticks=[-8, -4, 0]); cb.outline.set_linewidth(.5); cb.ax.set_yticklabels(["$10^{-8}$", "$10^{-4}$", "1"]); cb.ax.tick_params(length=2, left=False); cb.set_label("intensity", labelpad=1)
    print("fig1: inset band", b["center"] * A, "time", q["times"][-1], "periods; peak at x, z", xm[np.unravel_index(lg.argmax(), lg.shape)[1]], zm[np.unravel_index(lg.argmax(), lg.shape)[0]])
    tag(fig, ax, "b", dx=.066, dy=-.012, size=9.5)
    # c: density of states at c = 1% over the whole recorded range (grey: perfect crystal); d: <ln g> of the 16a cubes there
    p = load("phase"); x = LEVEL + np.asarray(p["d"]); cf = np.asarray(p["c"]); ye = np.concatenate([[cf[0] - (cf[1] - cf[0]) / 2], (cf[1:] + cf[:-1]) / 2, [cf[-1] + (cf[-1] - cf[-2]) / 2]])
    dx = x[1] - x[0]; xe = np.concatenate([x - dx / 2, [x[-1] + dx / 2]])
    wd = load("wide"); fw = np.asarray(wd["f"]); XW = (.42, fw[-1] + (fw[1] - fw[0]) / 2); q = wd["dos"]; fd = np.asarray(q["f"]); LO = .05
    g = load("dos"); bins = np.arange(0, .8001, .005); h = np.zeros(len(bins) - 1)
    for u in g["grid"]:
        h += u["weight"] * u["mult"] * np.histogram(u["f"], bins)[0]
    ax = inch(fig, X1, Y, w1, h0); ax.fill_between(bins[:-1] + .0025, LO, np.maximum(h / (g["N"] ** 3 * .005), LO), step="mid", color="#d4d4d4", lw=0, zorder=1)
    dos, lo, hi = (np.asarray(q[k], float) for k in ("dos", "lo", "hi"))  # below the display range the curve is broken, not drawn along the lower limit
    ax.fill_between(fd, np.maximum(lo, LO), np.maximum(hi, LO), where=hi > LO, color=RAMP(.5), alpha=.35, lw=0, zorder=2); ax.plot(fd, np.where(dos > LO, dos, np.nan), color=RAMP(1.), lw=1.1, zorder=3)
    ax.set_yscale("log"); ax.set_ylim(LO, 700); ax.set_yticks([.1, 1, 10, 100]); ax.set_yticklabels(["0.1", "1", "10", "100"]); ax.minorticks_off(); ax.set_ylabel("density of states")
    ax.plot([LEVEL], [1], marker="v", color=INK, ms=4, mew=0, clip_on=False, zorder=6, transform=ax.get_xaxis_transform()); ax.text(LEVEL, .95, r"$\omega_0$", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
    ax.text(.517, 22, f"$c={q['c']:g}\\%$", color=RAMP(1.), ha="left", va="center"); ax.text(.596, 1.1, "perfect\ncrystal", color=MUTED, ha="center", va="center", fontsize=7)
    maps = [ax]; tag(fig, ax, "c", dx=.066, dy=-.012, size=9.5)
    ax = inch(fig, X2, Y, w2, h0); ax.fill_between(XW, ye[0], ye[-1], facecolor="#f3f3f3", edgecolor="#c8c8c8", hatch="////", lw=0, zorder=1)
    im = ax.pcolormesh(np.concatenate([fw - (fw[1] - fw[0]) / 2, [XW[1]]]), ye, np.asarray(wd["lng"]), cmap=COND, vmin=-10, vmax=2, shading="flat", rasterized=True, zorder=2)
    ax.add_patch(plt.Rectangle((xe[0], ye[0]), xe[-1] - xe[0], ye[-1] - ye[0], fill=False, ec=INK, lw=.7, zorder=6, clip_on=False))
    ax.set_xlabel(r"frequency $a/\lambda$"); ax.set_ylim(ye[0], ye[-1]); ax.set_yticks([1, 1.5, 2, 2.5]); ax.set_ylabel("$c$ (%)", labelpad=1); ax.tick_params(top=False, right=False); maps.append(ax); tag(fig, ax, "d", dx=.052, dy=-.012, size=9.5)
    for ax in maps:
        ax.set_xlim(*XW); ax.set_xticks([.45, .50, .55, .60]); gap_lines(ax)
    maps[0].set_xlabel(r"frequency $a/\lambda$"); cax = inch(fig, X2 + w2 + .05, Y, .07, h0); cb = fig.colorbar(im, cax=cax, extend="min", extendfrac=.08, ticks=[-10, -6, -2, 2]); cb.outline.set_linewidth(.5)
    cb.ax.tick_params(length=2, left=False); cb.set_label(LNG + ", $L=16a$", labelpad=-1); save(fig, "fig1")


YLIM = (-5.6, 1.0)  # <ln g> in Fig. 2(b)-(d) and Fig. S2(a)


def size_panel(c, pts, f, note=(.96, "top"), fs=6.5):
    """<ln g> against size at every concentration, labelled at the last point of each curve."""
    cs = sorted({q["c"] for q in pts}); col = {cc: RAMP(i / (len(cs) - 1)) for i, cc in enumerate(cs)}; ends = {}
    for cc in cs:
        q = sorted((v for v in pts if v["c"] == cc), key=lambda v: v["L"])
        c.errorbar([v["L"] for v in q], [v["mean"] for v in q], [v["se"] for v in q], color=col[cc], lw=1.1, marker="o", ms=3.0, mec="white", mew=.4, capsize=0, elinewidth=.8, zorder=3)
        ends.setdefault(q[-1]["L"], []).append((q[-1]["mean"], cc))
    for L, e in ends.items():  # one label per curve at its last point; curves that end together share a label
        groups = []
        for y, cc in sorted(e):
            if groups and y - groups[-1][-1][0] < (.35 if fs > 7 else .16):
                groups[-1].append((y, cc))
            else:
                groups.append([(y, cc)])
        for g in groups:
            c.annotate(", ".join(f"{cc:g}" for _, cc in g), (L, np.mean([y for y, _ in g])), xytext=(5, ({1.3: 1} if fs > 7 else {1.2: -1, 1.1: -1.5}).get(min(cc for _, cc in g), 0)), textcoords="offset points", va="center", fontsize=fs - .5, color=INK)
    zero(c, f["coef"][0]); c.text(31, f["coef"][0] + .05, r"$\ln g_c$", fontsize=fs, color=MUTED, va="bottom", ha="right")
    c.set_xscale("log"); c.set_xticks([8, 12, 16, 24]); c.set_xticklabels(["8", "12", "16", "24"]); c.minorticks_off(); c.set_xlim(7.2, 32); c.set_ylim(*YLIM)
    c.set_xlabel("size $L/a$"); c.set_ylabel(LNG); c.text(.04, note[0], "labels: $c$ (%)", transform=c.transAxes, fontsize=fs, color=MUTED, va=note[1], ha="left")


def fig2(cc=.9, name="fig2"):
    d = load("fit"); pts = d["points"]; f = next(v for v in d["fits"] if v["order"] == 3); sizes = sorted({int(q["L"]) for q in pts})
    w0, Y = 2.86, .40; h0 = w0 * 9 / 16; Y2 = Y + h0 + .40; fig = plt.figure(figsize=(W, Y2 + h0 + .39)); a0, a, c, b = (inch(fig, x, y, w0, h0) for x, y in ((.50, Y2), (4.14, Y2), (.50, Y), (4.14, Y)))  # two rows of panels of 16:9; b, c and d have one vertical scale
    # a: the bins around the vacancy level below the transition; shaded: the bins that enter b and c. A bin is not drawn where the
    # median transmittance is within a factor 100 of the single-precision floor (the rule of the slope map, phase.py)
    s = load("spectral"); xs = np.asarray(s[f"{cc:g}|8"]["x"]); det = 100 * (xs - LEVEL) / LEVEL; bw = det[1] - det[0]; k = abs(det) < 8.6 * bw
    for side in (-1, 1):
        a0.axvspan(side * .5 * bw, side * 4.5 * bw, color="#e3e3e3", lw=0, zorder=0)
    for L in [L for L in sizes if f"{cc:g}|{L}" in s]:
        q = s[f"{cc:g}|{L}"]; ok = np.median(np.asarray(q["lng"]), 0) - np.log(2 * np.pi * (L * xs) ** 2) >= np.log(1e-6)
        a0.errorbar(det[k & ok], np.asarray(q["mean"])[k & ok], np.asarray(q["se"])[k & ok], color=SIZE[L], lw=1.0, marker=MARK[L], ms=4, mec="white", mew=.4, capsize=0, elinewidth=.8, zorder=3)
        i0 = int(np.argmin(abs(det))); print("fig2a", L, "level bin", round(q["mean"][i0], 2), "+-", round(q["se"][i0], 2), "one bin away", round(q["mean"][i0 - 1], 2), round(q["mean"][i0 + 1], 2),
                                             "| four bins away", round(q["mean"][i0 - 4], 2), round(q["mean"][i0 + 4], 2), "| drawn out to", np.round(det[k & ok][[0, -1]], 2).tolist(), "of", int(k.sum()), "bins", int((k & ok).sum()))
    a0.plot([0], [1], marker="v", color=INK, ms=4, mew=0, clip_on=False, zorder=6, transform=a0.get_xaxis_transform()); a0.text(0, 1.03, r"$\omega_0$", transform=a0.get_xaxis_transform(), ha="center", va="bottom", fontsize=8)
    a0.set_xlim(-8.6 * bw, 8.6 * bw); a0.set_xticks([-.8, -.4, 0, .4, .8]); a0.set_xlabel(r"detuning $(\omega-\omega_0)/\omega_0$ (%)"); a0.set_ylabel(LNG); a0.text(.05, .93, f"$c={cc:g}\\%$", transform=a0.transAxes, va="top", color=INK)
    print("fig2a: bin", round(bw, 4), "% ; shaded", round(.5 * bw, 3), "to", round(4.5 * bw, 3), "%, bin centres", np.round(det[(abs(det) > .5 * bw) & (abs(det) < 4.5 * bw)], 3).tolist())
    # b: <ln g> against concentration, with the density in units of the decay length of one vacancy on the upper scale
    xi = decay_length()[0]; X = lambda c: np.cbrt(16 * np.asarray(c, float) / 100) * xi; Xi = lambda q: 100 * (np.asarray(q, float) / xi) ** 3 / 16
    a.axvspan(CC[0] - CC[1], CC[0] + CC[1], color="#e3e3e3", lw=0, zorder=0)
    for L in sizes:
        q = sorted((v for v in pts if v["L"] == L), key=lambda v: v["c"])
        a.errorbar([v["c"] for v in q], [v["mean"] for v in q], [v["se"] for v in q], color=SIZE[L], lw=1.2, marker=MARK[L], ms=4.2, mec="white", mew=.4,
                   capsize=0, elinewidth=.8, label=f"$L={L}a$", zorder=3)
    a.set_xlabel("vacancy concentration $c$ (%)"); a.set_ylabel(LNG)
    a.set_ylim(*YLIM); a.text(CC[0], .03, "$c_c$", transform=a.get_xaxis_transform(), ha="center", va="bottom", color=INK, fontsize=8); a.tick_params(top=False)
    top = a.secondary_xaxis("top", functions=(X, Xi)); top.set_xticks([.20, .22, .24, .26, .28, .30]); top.set_xticklabels(["0.20", "", "0.24", "0.26", "0.28", "0.30"]); top.set_xlabel(r"$n^{1/3}\xi$", labelpad=3); top.tick_params(direction="in")
    for xv, lab in ((.24, "Lifshitz model"), (.26, "doped semiconductors")):  # reference values, marked from the upper scale
        a.plot([Xi(xv)] * 2, [.90, 1], transform=a.get_xaxis_transform(), color=INK, lw=1.1, solid_capstyle="butt", zorder=4)
    print("fig2b: xi", round(xi, 4), "c at 0.24, 0.26:", round(float(Xi(.24)), 3), round(float(Xi(.26)), 3), "| n^(1/3) xi at c_c", np.round(X([CC[0] - CC[1], CC[0], CC[0] + CC[1]]), 3).tolist(), "| 1/n_c^(1/3)", round(float(xi / X(CC[0])), 2), "a")
    # c: collapse
    u = lambda cc, L: (cc - f["cc"]) * (L / 16) ** (1 / f["nu"])
    us = np.asarray([u(v["c"], v["L"]) for v in pts]); grid = np.linspace(us.min() - .02, us.max() + .02, 300)
    b.plot(grid, np.polyval(f["coef"][::-1], grid), color=INK, lw=1.1, zorder=2)
    for L in sizes:
        q = [v for v in pts if v["L"] == L]
        b.errorbar([u(v["c"], L) for v in q], [v["mean"] for v in q], [v["se"] for v in q], color=SIZE[L], ls="none", marker=MARK[L], ms=4.4, mec="white", mew=.4,
                   capsize=0, elinewidth=.8, zorder=3)
    b.axvline(0, color=MUTED, lw=.5, ls=(0, (2, 2)), zorder=1); b.set_ylim(*YLIM)
    b.legend(*a.get_legend_handles_labels(), frameon=False, loc="center right", bbox_to_anchor=(1., .42), handlelength=1.8, borderaxespad=.5, labelspacing=.3)
    b.set_xlabel(r"$(c-c_c)\,[L/(16a)]^{1/\nu}$ (%)")
    b.text(.06, .93, "localized", transform=b.transAxes, color=LOC, ha="left", va="top"); b.text(.95, .07, "conducting", transform=b.transAxes, color=CON, ha="right", va="bottom")
    size_panel(c, pts, f, (.05, "bottom"), 7.5)  # c: <ln g> against size at every concentration
    c.set_xlabel("sample size $L/a$"); b.set_ylabel(LNG)
    for ax in (a, b, c):
        ax.set_yticks([-4, -2, 0])
    for ax, t in ((a0, "a"), (a, "b"), (c, "c"), (b, "d")):
        tag(fig, ax, t, dx=.066, dy=-.01, size=9.5)
    save(fig, name)


def fig3():
    p = load("phase"); x = LEVEL + np.asarray(p["d"]); h1, h2, Y, Y2 = 1.20, 1.72, .40, 2.46; H = Y2 + h1 + .11; XL, XR, wf = .56, 4.16, 2.84; fig = plt.figure(figsize=(W, H))
    cf = np.asarray(p["c"]); ye = np.concatenate([[cf[0] - (cf[1] - cf[0]) / 2], (cf[1:] + cf[:-1]) / 2, [cf[-1] + (cf[-1] - cf[-2]) / 2]]); dx = x[1] - x[0]; xe = np.concatenate([x - dx / 2, [x[-1] + dx / 2]])
    TICKS = [.496, .500, .504, .508]
    # a, b: spectra at 1% and 2% for the four sizes, on the same scales
    for i, cc in enumerate(("1", "2")):
        ax = inch(fig, (XL, XR)[i], Y2, wf, h1)
        for L in (8, 12, 16, 24):
            k = p["spectra"][cc][str(L)]; mu, se = np.asarray(k["mean"], float), np.asarray(k["se"], float)
            ax.fill_between(x, mu - se, mu + se, color=SIZE[L], alpha=.25, lw=0); ax.plot(x, mu, color=SIZE[L], lw=1.2, label=f"${L}a$")
        ax.axvline(LEVEL, color=MUTED, lw=.5, ls=(0, (2, 2)), zorder=1); ax.set_xlim(x[0], x[-1]); ax.set_ylim(-11, 2.4); ax.set_yticks([-8, -4, 0])
        ax.set_xticks(TICKS); ax.set_xticklabels([f"{t:.3f}" for t in TICKS]); ax.set_ylabel(LNG, labelpad=1); ax.set_xlabel(r"frequency $a/\lambda$", labelpad=2); ax.text(.04, .93, f"$c={cc}\\%$", transform=ax.transAxes, va="top", color=INK)
        if i:
            ax.legend(frameon=False, loc="lower center", ncol=4, handlelength=1.0, borderaxespad=.3, columnspacing=.8, handletextpad=.3)
        tag(fig, ax, "ab"[i], dx=.072, dy=-.02, size=9.5)
    # d: Thouless number and conductance of the 24a cubes, on the frequency axis of a and b
    ax = inch(fig, XR, Y, wf, h2); ls, dec = load("linesum"), load("decay"); zero(ax, 1); C2, C1 = RAMP(1.), RAMP(.35)
    for key, col, mk, lab in (("2", C2, dict(marker="o", mfc=C2, mec="white", mew=.4, ms=5), "2%"), ("1", C1, dict(marker="s", mfc="white", mec=C1, mew=1.0, ms=4.2), "1%")):
        xg, g = np.array(dec[key]["x"]) * A, np.array(dec[key]["g"]); ax.plot(xg, g, color=col, lw=1.3, zorder=2, label=f"$g$, {lab}")
        q = [s for s in ls[key]["rows"] if s["n"] >= 5]; xc = np.array([(s["lo"] + s["hi"]) / 2 * A for s in q]); th = np.array([s["th"] for s in q])
        lo, hi = np.array([max(s["q1"], 1e-5) for s in q]), np.array([s["q3"] for s in q])
        ax.errorbar(xc, th, yerr=[th - np.minimum(lo, th), hi - th], ls="none", color=col, elinewidth=1.0, capsize=0, zorder=4, label=f"$\\delta$, {lab}", **mk)
    ax.set_yscale("log"); ax.set_ylim(1e-4, 300); ax.set_xlim(x[0], x[-1]); ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100]); ax.minorticks_off()
    ax.set_xticks(TICKS); ax.set_xticklabels([f"{t:.3f}" for t in TICKS]); ax.set_xlabel(r"frequency $a/\lambda$"); ax.set_ylabel(r"$\delta$, $g$ ($L=24a$)", labelpad=1)
    h, l = ax.get_legend_handles_labels(); o = [2, 3, 0, 1]
    ax.legend([h[i] for i in o], [l[i] for i in o], frameon=False, loc="upper center", ncol=4, handlelength=1.1, borderaxespad=.3, columnspacing=1.1, handletextpad=.4)
    tag(fig, ax, "d", dx=.072, dy=-.02, size=9.5)
    # c: slope of <ln g> against ln L in units of its error, with the mobility edges
    ax = inch(fig, XL, Y, 2.42, h2); Z = np.asarray(p["slope"], float) / np.maximum(np.asarray(p["err"], float), 1e-9)
    Z = np.ma.array(np.clip(Z, -4, 4), mask=np.asarray(p["mask"], bool) | ~np.isfinite(Z))
    im = ax.pcolormesh(xe, ye, Z, cmap=DIV, vmin=-4, vmax=4, shading="flat", rasterized=True)
    ed = load("edges"); cl = np.linspace(cf[0], cf[-1], 80); dl = LEVEL / 100 * (cl / ed["power"]["A"]) ** (1 / ed["power"]["p"])  # c = A D^p, D: distance from the level in percent
    for side in (-1, 1):
        q = [v for v in ed["edges"] if v["side"] == side]; xb = LEVEL + np.array([v["d"] for v in q]); yb, lo, hi = (np.array([v[k] for v in q]) for k in ("c", "lo", "hi"))
        ax.plot(LEVEL + side * dl, cl, color="white", lw=2.6, zorder=4, solid_capstyle="butt"); ax.plot(LEVEL + side * dl, cl, color=INK, lw=1.3, zorder=5, solid_capstyle="butt")
        ax.errorbar(xb, yb, yerr=[yb - lo, hi - yb], ls="none", color=INK, marker="o", ms=4., mfc=INK, mec="white", mew=.5, elinewidth=.9, capsize=0, zorder=6)
    for mec, mew in (("white", 2.0), (INK, .9)):  # the two frequencies of the pulse in Fig. 4(a)
        ax.plot([.4970, LEVEL], [1.25, 1.25], ls="none", marker="o", ms=6, mfc="none", mec=mec, mew=mew, zorder=7)
    ax.set_xlim(xe[0], xe[-1]); ax.set_ylim(ye[0], ye[-1]); ax.set_yticks([.75, 1, 1.25, 1.5, 1.75, 2, 2.5]); ax.set_xticks(TICKS); ax.set_xticklabels([f"{t:.3f}" for t in TICKS])
    ax.set_xlabel(r"frequency $a/\lambda$"); ax.set_ylabel("vacancy concentration $c$ (%)"); ax.tick_params(top=False, right=False)
    ax.text(LEVEL, 2.3, "conducting", ha="center", va="center", color="white", fontweight="bold")
    for xt in (.4969, .5094):
        ax.text(xt, 1.45, "localized", ha="center", va="center", color="white", fontweight="bold")
    cax = inch(fig, XL + 2.42 + .05, Y, .07, h2); cb = fig.colorbar(im, cax=cax, extend="both", extendfrac=.06, ticks=[-4, -2, 0, 2, 4]); cb.outline.set_linewidth(.5)
    cb.ax.tick_params(length=2, left=False); cb.set_label(r"slope of " + LNG + r" / error", labelpad=0); tag(fig, ax, "c", dx=.072, dy=-.02, size=9.5)
    save(fig, "fig3")


# The same sample and source recorded every 0.2a (loc16h): rows file, (case, index), band of the coarse record -> band here.
SHARP = {("LD200-D3", 0): ("rows/loc16h.json", ("LH200-D3", 0), {0: 0, 2: 1, 4: 2})}
_sharp = {}


def still_source(r, nb, up):
    """Row, band and upsampling for the renderings: the record at 0.2a where the sample has one."""
    key = (r["case"], r["index"])
    if key not in SHARP or not os.path.exists(os.path.join(ROOT, SHARP[key][0])):
        return r, nb, up
    path, show, bands = SHARP[key]  # a negative factor marks the record at 0.2a for stills()
    if key not in _sharp:
        _sharp[key] = next(x for x in json.load(open(os.path.join(ROOT, path), encoding="utf-8"))["rows"] if (x["case"], x["index"]) == show)
    return _sharp[key], bands[nb], -2


NEON = LinearSegmentedColormap.from_list("neon", ["#ff9aae", "#ff3358", "#ff0030", "#e8001e"])  # 3D light: pale pink to neon red


def stills(r, nb, times, cache, floor=3.5, up=3, px=800, ref=None):
    r, nb, up = still_source(r, nb, up); sharp = up < 0; up = abs(up); floor = 3. if sharp else floor
    v = r["volume"]; kept = np.array(v["kept"]); names = [f"{cache}/{r['case']}_{r['index']}_{nb}_{int(T)}.png" for T in times]
    if all(os.path.exists(n) for n in names):
        return [plt.imread(n) for n in names]
    import pyvista as pv
    from scipy.ndimage import zoom
    os.makedirs(cache, exist_ok=True); b = v["bands"][nb]
    env = np.frombuffer(zlib.decompress(base64.b64decode(b["env"])), np.uint8).reshape([len(kept)] + v["shape"]).astype(np.float32)
    # log10 below the brightest voxel from 1,000 periods on, (t, y, z, x): before that the near field of the source outshines the mode
    lg = (env / 255. - 1) * v["decades"]
    if sharp:  # at 0.2a the record resolves the field inside a cell and its floor lies 3.3 decades below the brightest voxel of the mode:
        from scipy.ndimage import gaussian_filter  # voxels at the floor count as no light, and the intensity is averaged over 0.3a
        lg = np.log10(np.maximum(np.stack([gaussian_filter(np.where(e > 0, 10. ** q, 0.), 1.5, mode=("wrap", "nearest", "wrap")) for q, e in zip(lg.astype(np.float64), env)]), 1e-30)).astype(np.float32)
    lg = np.clip(lg - (lg[kept >= 1000].max() if ref is None else ref), -floor - 1, .5)
    x, y, z = (np.array(v[k]) / A for k in ("x_um", "y_um", "z_um")); L, Wd = r["L"] / A, r["W"] / A
    for T, name in zip(times, names):
        j = int(np.argmin(abs(kept - T))); q = zoom(lg[j], up, order=3, mode="nearest", grid_mode=True)
        g = pv.ImageData(dimensions=(len(x) * up, len(y) * up, len(z) * up), spacing=tuple((s[1] - s[0]) / up for s in (x, y, z)),
                         origin=tuple(s[0] - (s[1] - s[0]) * (up - 1) / (2 * up) for s in (x, y, z)))
        g["s"] = np.clip(q, -floor, 0).transpose(1, 0, 2).ravel(order="C").astype(np.float32)
        pl = pv.Plotter(off_screen=True, window_size=(px, px)); pl.set_background("white")  # white ground, light in neon red
        pl.add_mesh(pv.Box(bounds=(-Wd / 2, Wd / 2, -Wd / 2, Wd / 2, -L / 2, L / 2)), style="wireframe", color="#9c9c9c", line_width=1.5)
        pl.add_mesh(pv.Sphere(radius=.3, center=np.array(r["position"]) / A), color="#222222")
        pl.add_volume(g, scalars="s", cmap=NEON, clim=(-floor, 0), opacity=np.linspace(0, 1, 32) ** 1.3, shade=False, show_scalar_bar=False, blending="composite", opacity_unit_distance=.35)
        pl.camera_position = [(2.3 * Wd, -2.3 * Wd, 1.25 * Wd), (0, 0, 0), (0, 0, 1)]; pl.camera.zoom(1.12); pl.screenshot(name); pl.close()
    return [plt.imread(n) for n in names]


def early_stills(r, bands, T=20):
    """First column of Fig. 4(a): the same pulse in bands four times wider (r.m.s. 0.3% of the frequency), which resolve the first periods.
    The brightness has the scale of the later stills, both relative to the largest energy of the band."""
    q = json.load(open(os.path.join(ROOT, PATHS["early"]), encoding="utf-8"))["rows"][0]; v, V = r["volume"], q["volume"]; late = np.array(v["kept"]) >= 1000; out = []
    for i, nb in enumerate(bands):
        b, B = v["bands"][nb], V["bands"][i]; e = b["env_top"] if "env_top" in b else np.frombuffer(zlib.decompress(base64.b64decode(b["env"])), np.uint8).reshape([len(late)] + v["shape"])[late].max()
        ref = (e / 255. - 1) * v["decades"] + b["top"] - B["top"] + (max(B["ln_power"]) - max(b["ln_power"])) / np.log(10)
        out.append(stills(dict(q, case=q["case"] + "-early"), i, (T,), os.path.join(ROOT, "analysis/records/stills"), ref=ref)[0])
    return T, out


def cloud(r, nb):
    """Radius of the band intensity about its own centre against the kept times, from the 8-bit record."""
    v = r["volume"]; b = v["bands"][nb]; kept = np.array(v["kept"])
    if "radius" in b:  # reduced record: the radius is stored, the intensity is not
        rc = np.array(b["radius"]); rc[np.exp(np.interp(kept, v["times"], b["ln_power"]) - max(b["ln_power"])) < 1e-2] = np.nan; return kept, rc
    env = np.frombuffer(zlib.decompress(base64.b64decode(b["env"])), np.uint8).reshape([len(kept)] + v["shape"]).astype(np.float64)
    I = 10. ** ((env / 255. - 1) * v["decades"]); I[env == 0] = 0  # (t, y, z, x)
    x, y, z = (np.array(v[k]) / A for k in ("x_um", "y_um", "z_um")); Y, Z, X = np.meshgrid(y, z, x, indexing="ij")
    w = I.reshape(len(kept), -1); s = np.maximum(w.sum(1), 1e-300); P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    c = (w @ P) / s[:, None]; rc = np.sqrt(np.maximum((w @ (P ** 2).sum(1)) / s - (c ** 2).sum(1), 0))
    lp = np.interp(kept, v["times"], b["ln_power"]); rc[np.exp(lp - max(b["ln_power"])) < 1e-2] = np.nan  # the record holds five decades below its peak
    return kept, rc


def fig4(rows_path=PATHS["rows3d"], show=SHOW, bands=(0, 2), name="fig4", label_y=.77, size_path=PATHS["half"], mid=10000, more=(), wide=False):
    """`more`: further localized bands drawn in (b) and (c); `wide`: (c) over the whole width and no (d)."""
    rows = [r for r in json.load(open(os.path.join(ROOT, rows_path), encoding="utf-8"))["rows"] if "volume" in r]
    r = next(q for q in rows if (q["case"], q["index"]) == show); v = r["volume"]; t = np.array(v["times"]); kept = np.array(v["kept"]); T0 = 1000
    BANDS = ((bands[0], "localized", LOC), (bands[1], "conducting", CON)); TIMES = (300, 2000, mid, kept[-1]); row = bool(size_path); H = 4.30 if row else 5.1; fig = plt.figure(figsize=(W, H)); YB, WB, HB = .40, 2.88, 1.30; S, YS = 1.02, 2.02  # stills of side S from YS upwards
    if row:
        T1, first = early_stills(r, bands); TIMES = (T1,) + TIMES[1:]
    x0, gap, w = .07, .006, .145; h = w * W / H; top = .955; low = top - 2 * h - gap * W / H
    for i, (nb, label, col) in enumerate(BANDS):
        b = v["bands"][nb]; lp = np.array(b["ln_power"])
        for j, (T, img) in enumerate(zip(TIMES, [first[i]] + stills(r, nb, TIMES[1:], os.path.join(ROOT, "analysis/records/stills")) if row else stills(r, nb, TIMES, os.path.join(ROOT, "analysis/records/stills")))):
            ax = inch(fig, .42 + j * (S + .03), YS + (1 - i) * (S + .03), S, S) if row else fig.add_axes([x0 + j * (w + gap), top - (i + 1) * h - i * gap * W / H, w, h]); ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
            left = 100 * float(np.exp(np.interp(T, t, lp) - lp.max()))
            if j or not row:  # at the first time the source still emits
                ax.text(.05, .05, f"{left:.0f}% left" if left >= 10 else f"{left:.2g}% left", transform=ax.transAxes, color=INK, fontsize=7.5 if row else 6.5, va="bottom")
            if i == 0:
                ax.set_title(f"{T:,.0f} periods".replace(",", "\u2009"), fontsize=7.5 if row else 7, pad=3, color=INK)
            if j == 0 and row:
                ax.set_ylabel(f"{label}\n$a/\\lambda={b['center'] * A:.4f}$", color=col, labelpad=3)
                if i == 0:
                    fig.text(.03 / W, (YS + 2 * S + .05) / H, "a", fontsize=9.5, fontweight="bold", va="bottom", ha="left", color=INK)
            elif j == 0:
                ax.set_ylabel(f"{label}\n$a/\\lambda={b['center'] * A:.4f}$", color=col, labelpad=3)
                if i == 0:
                    tag(fig, ax, "a", dx=.065, dy=.012)
    fa = lambda nb: f"$a/\\lambda={v['bands'][nb]['center'] * A:.4f}$"; end = kept[-1] / 1e3; lowest = 1.
    ax = inch(fig, 5.29, YS + .37, 1.73, 2 * S + .03 - .37) if row else fig.add_axes([.775, low + .085, .21, top - low - .085])
    ALL = BANDS + tuple((nb, "localized", LOC) for nb in more)
    for nb, label, col in ALL:
        for q in rows:
            tt = np.array(q["volume"]["times"]); lp = np.array(q["volume"]["bands"][nb]["ln_power"]); k = tt >= T0; y = np.exp(lp[k] - np.interp(T0, tt, lp))
            ax.semilogy(tt[k] / 1e3, y, color=col, lw=1.1 if row else .9, alpha=.85); lowest = min(lowest, y.min()); print(name, label, q["case"], q["index"], "energy at the end / at 1,000 periods", f"{y[-1]:.2g}")
    ax.set_xlim(T0 / 1e3, end); ax.set_ylim(10. ** np.floor(np.log10(lowest)), 3); ax.minorticks_off(); ax.locator_params(axis="x", nbins=5)
    ax.set_xlabel(r"time ($10^{3}$ periods)"); ax.set_ylabel("energy in the sample\n(relative to 1\u2009000 periods)")
    ax.text(.05, .05, "conducting, " + fa(bands[1]), transform=ax.transAxes, color=CON); ax.text(.95, label_y, "localized" if more else "localized, " + fa(bands[0]), transform=ax.transAxes, color=LOC, ha="right"); tag(fig, ax, "b", dx=.082 if row else .088, dy=.012, size=9.5 if row else 8.5)
    ax = inch(fig, .50, YB, WB, HB) if row else fig.add_axes([.07, .085, .915 if wide else .40, .37]); L = r["L"] / A; at2 = {}
    for nb, label, col in ALL:
        for q in rows:
            kk, rc = cloud(q, nb); ax.plot(kk / 1e3, rc, color=col, lw=1.1 if row else .9, alpha=.85); at2.setdefault(nb, []).append(rc[int(np.argmin(abs(kk - 2000)))])
        print(name, label, "radius at 2,000 periods", np.round(at2[nb], 1).tolist())
    ax.axhline(L / 2, color=MUTED, lw=.7, ls=(0, (4, 2))); ax.text(.97, L / 2 + .15, "light spread evenly" if row else "light spread evenly over the sample", transform=ax.get_yaxis_transform(), ha="right", va="bottom", color=MUTED, fontsize=7.5 if row else 6.5)
    ax.set_xlim(0, end); ax.set_ylim(0, 9.8 * L / 16); ax.locator_params(axis="x", nbins=5); ax.set_xlabel(r"time ($10^{3}$ periods)"); ax.set_ylabel("radius of the light ($a$)"); tag(fig, ax, "c", dx=.066 if row else .052, size=9.5 if row else 8.5)
    if wide:
        return save(fig, name)
    ax = inch(fig, 4.14, YB, WB, HB) if row else fig.add_axes([.56, .085, .425, .37]); rng = np.random.default_rng(1)
    if size_path:  # sizes at c = 2%: radius of the smallest sphere that holds half of the light (half_radius.py), early and at the end of the 40a record
        pr = json.load(open(os.path.join(ROOT, size_path), encoding="utf-8")); ax.text(.04, .92, "$c=2\\%$", transform=ax.transAxes, color=INK, va="top")
        sizes = sorted({int(k.split("|")[0]) for k in pr}); top = max(sizes) + 6; k = (3 / (8 * np.pi)) ** (1 / 3); s = np.array([11, top])
        for key, col in (("localized", LOC), ("conducting", CON)):
            for size in sizes:
                for T, off, style in ((5000, 0, dict(ms=4.2, mfc=col, mec="white", mew=.4)), (14500, 2.7, dict(ms=3.8, mfc="none", mec=col, mew=.8))):
                    y = [q["r50"] for q in pr[f"{size}|{key}"] if q["t"] == T and q["left"] >= .01]
                    ax.plot(size + off + np.linspace(-1, 1, len(y)), y, ls="none", marker="o", **style); print(name, "d", key, size, T, np.round(sorted(y), 1).tolist())
        ax.set_xlim(11, top); ax.set_ylim(0, 21); ax.plot(s, k * s, color=MUTED, lw=.7, ls=(0, (4, 2))); box = ax.get_position()
        ax.text(27, k * 27 + .5, "light spread evenly", color=MUTED, fontsize=7.5, rotation=np.degrees(np.arctan(k * (box.height * H / 21) / (box.width * W / (top - 11)))), ha="center", va="bottom")
        ax.text(37.8, 12, "conducting,\n$a/\\lambda=0.5030$", color=CON, ha="right", va="center", fontsize=7.5); ax.text(37.8, 7.2, "localized,\n$a/\\lambda=0.49525$", color=LOC, ha="right", va="center", fontsize=7.5)
        ax.set_xticks(sizes); ax.set_yticks([0, 5, 10, 15, 20]); ax.set_ylabel("radius with half\nof the light ($a$)")
    else:
        for nb, label, col in BANDS:
            y = np.array(at2[nb]); ax.plot(L * (1 + .012 * rng.standard_normal(len(y))), y, ls="none", marker="o", ms=3.4, mfc=col, mec="white", mew=.4, alpha=.9)
        s = np.linspace(12, 46, 10); ax.plot(s, s / 2, color=MUTED, lw=.7, ls=(0, (4, 2))); ax.text(30, 15.6, "even filling, $L/2$", color=MUTED, fontsize=6.5, rotation=22, ha="center", va="bottom")
        ax.set_xlim(12, 46); ax.set_ylim(0, 24); ax.set_xticks([16, 24, 40]); ax.set_ylabel("radius at 2\u2009000 periods ($a$)")
    ax.set_xlabel("sample size $L/a$"); tag(fig, ax, "d", dx=.066 if row else .052, size=9.5 if row else 8.5)
    save(fig, name)


def fig4cmp(name="fig4_compare"):
    """Two concentrations side by side: renderings, energy and radius, on common vertical scales."""
    sets = (("rows/loc16b.json", ("LD200-D3", 0), (0, 2), "$c=2\\%$"), ("analysis/records/fig4_rows.json", ("LC125-D2", 0), (0, 2), "$c=1.25\\%$"))
    H = 6.6; fig = plt.figure(figsize=(W, H)); T0 = 1000; gap = .005; wcol = .415; w = (wcol - 2 * gap) / 3; h = w * W / H; top = .945
    for n, (path, show, bands, title) in enumerate(sets):
        rows = [r for r in json.load(open(os.path.join(ROOT, path), encoding="utf-8"))["rows"] if "volume" in r]; x0 = .08 + n * .495
        r = next(q for q in rows if (q["case"], q["index"]) == show); v = r["volume"]; t = np.array(v["times"]); kept = np.array(v["kept"]); end = kept[-1] / 1e3
        BANDS = ((bands[0], "localized", LOC), (bands[1], "conducting", CON)); TIMES = (300, 2000, kept[-1])
        fig.text(x0 + wcol / 2, top + .032, title + f", $L={r['L'] / A:.0f}a$", ha="center", va="bottom", fontsize=8, fontweight="bold", color=INK)
        for i, (nb, label, col) in enumerate(BANDS):
            b = v["bands"][nb]; lp = np.array(b["ln_power"])
            for j, (T, img) in enumerate(zip(TIMES, stills(r, nb, TIMES, os.path.join(ROOT, "analysis/records/stills")))):
                ax = fig.add_axes([x0 + j * (w + gap), top - (i + 1) * h - i * gap * W / H, w, h]); ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
                left = 100 * float(np.exp(np.interp(T, t, lp) - lp.max()))
                ax.text(.05, .05, f"{left:.0f}% left" if left >= 10 else f"{left:.2g}% left", transform=ax.transAxes, color=INK, fontsize=6, va="bottom")
                if i == 0:
                    ax.set_title(f"{T:,.0f} periods".replace(",", "\u2009"), fontsize=6.5, pad=2, color=INK)
                if j == 0:
                    ax.set_ylabel(f"{label}\n$a/\\lambda={b['center'] * A:.4f}$", color=col, labelpad=2, fontsize=6.5)
                    if i == 0:
                        tag(fig, ax, "ab"[n], dx=.06, dy=.03)
        low = top - 2 * h - gap * W / H; ax = fig.add_axes([x0, low - .275, wcol, .215])
        for nb, label, col in BANDS:
            for q in rows:
                tt = np.array(q["volume"]["times"]); lp = np.array(q["volume"]["bands"][nb]["ln_power"]); k = tt >= T0; ax.semilogy(tt[k] / 1e3, np.exp(lp[k] - np.interp(T0, tt, lp)), color=col, lw=.9, alpha=.85)
        ax.set_xlim(T0 / 1e3, end); ax.set_ylim(1e-6, 3); ax.set_yticks([1e-6, 1e-4, 1e-2, 1]); ax.minorticks_off(); ax.locator_params(axis="x", nbins=5); ax.set_xlabel(r"time ($10^{3}$ periods)")
        ax.text(.04, .06, "conducting", transform=ax.transAxes, color=CON); ax.text(.96, .765, "localized", transform=ax.transAxes, color=LOC, ha="right"); tag(fig, ax, "cd"[n], dx=.06)
        if n == 0:
            ax.set_ylabel("energy in the sample\n(relative to 1\u2009000 periods)")
        ax = fig.add_axes([x0, .065, wcol, .205]); L = r["L"] / A
        for nb, label, col in BANDS:
            rad = []
            for q in rows:
                kk, rc = cloud(q, nb); ax.plot(kk / 1e3, rc, color=col, lw=.9, alpha=.85); rad.append(rc[int(np.argmin(abs(kk - 2000)))])
            print(name, title, label, "radius at 2,000 periods", np.round(rad, 1).tolist())
        ax.axhline(L / 2, color=MUTED, lw=.7, ls=(0, (4, 2))); ax.text(.97, L / 2 + .15, "even filling", transform=ax.get_yaxis_transform(), ha="right", va="bottom", color=MUTED, fontsize=6.5)
        ax.set_xlim(0, end); ax.set_ylim(0, 9.8); ax.locator_params(axis="x", nbins=5); ax.set_xlabel(r"time ($10^{3}$ periods)"); tag(fig, ax, "ef"[n], dx=.06)
        if n == 0:
            ax.set_ylabel("radius of the light ($a$)")
    save(fig, name)


def fig5():
    H = 3.0; fig = plt.figure(figsize=(W, H))
    # a: one line of the lower localized band in the full cube, on the plane z through the centre of the control
    case = json.load(open(os.path.join(ROOT, PATHS["ctlcfg"]), encoding="utf-8"))["cases"]; centre = case[0]["vacancy_within"]["centre_a"]; radii = [q["vacancy_within"]["radius_a"] for q in case]
    r = next(q for q in json.load(open(os.path.join(ROOT, PATHS["rows_sharp"]), encoding="utf-8"))["rows"] if (q["case"], q["index"]) == ("LH200-D0", 0)); v = r["volume"]; b = v["bands"][0]
    e = unpack(b["line_env"][0], np.uint8, v["shape"]).astype(np.float64); I = np.where(e > 0, 10. ** ((e / 255. - 1) * v["decades"]), 0.)  # (y, z, x)
    x, y, z = (np.array(v[k]) / A for k in ("x_um", "y_um", "z_um")); kz = np.sort(np.argsort(abs(z - centre[2]))[:2]); sec = I[:, kz].mean(1); floor = -5.
    lg = np.log10(np.maximum(sec / sec.max(), 10. ** (floor - 1))); dx = x[1] - x[0]; s = .335; ax = fig.add_axes([.065, .145, s, s * W / H])
    im = ax.imshow(np.clip(lg, floor, 0), origin="lower", cmap="magma", vmin=floor, vmax=0, interpolation="nearest", extent=[x[0] - dx / 2, x[-1] + dx / 2, y[0] - dx / 2, y[-1] + dx / 2])
    for R in (3, 6):
        ax.add_patch(plt.Circle(centre[:2], R, fill=False, ec="white", lw=.8, ls=(0, (4, 2)))); ax.text(centre[0] + R * np.cos(.8), centre[1] - R * np.sin(.8) - .15, f"${R}a$", color="white", ha="left", va="top", fontsize=6.5)
    ax.plot([centre[0]], [centre[1]], marker="+", color="white", ms=5, mew=.7); ax.set_xlim(-8, 8); ax.set_ylim(-8, 8); ax.set_xticks([-8, -4, 0, 4, 8]); ax.set_yticks([-8, -4, 0, 4, 8])
    ax.set_xlabel("$x/a$"); ax.set_ylabel("$y/a$", labelpad=1); ax.tick_params(color="white", which="both"); tag(fig, ax, "a")
    for sp in ax.spines.values():
        sp.set_edgecolor(INK)
    cax = fig.add_axes([.065 + s + .012, .145, .012, s * W / H]); cb = fig.colorbar(im, cax=cax, ticks=[-5, -4, -3, -2, -1, 0]); cb.outline.set_linewidth(.5); cb.ax.tick_params(length=2, left=False)
    cb.set_label(r"$\log_{10}$ intensity", labelpad=2)
    print("fig5a: line a/lambda", round(b["line_x"][0] * A, 5), "planes z/a", z[kz].tolist(), "centre", centre, "radii", radii, "| lowest level of the section", round(float(lg[sec > 0].min()), 2), "| share of the section inside 3a, 6a:",
          [round(float(sec[(x[None] - centre[0]) ** 2 + (y[:, None] - centre[1]) ** 2 < R * R].sum() / sec.sum()), 3) for R in (3, 6)])
    # b: radius against the number of vacancies kept; the full cube stands apart
    ax = fig.add_axes([.555, .145, .43, s * W / H]); d = load("ctl"); n = np.array(d["removed"]); R = np.array(d["R"]); FULL = 2000.
    get = lambda name: (np.array([q["rms"] for q in d["bands"][name]["control"]]), d["bands"][name]["full"]["rms"])
    ax.plot(n, np.sqrt(3 / 5 * R ** 2 + .90 ** 2), color=MUTED, lw=.7, ls=(0, (4, 2)), label="cluster filled evenly")
    for name, col, mk, lab, first in (("centre", CON, "o", "conducting, 0.5030", 0), ("low", LOC, "s", "localized, 0.4953", 1), ("high", LOC, "^", "localized, 0.5108", 1)):
        yc, yf = get(name); ax.plot(n[first:], yc[first:], color=col, lw=1.1, marker=mk, ms=3.8, mec="white", mew=.4, label=lab); ax.plot([FULL], [yf], ls="none", color=col, marker=mk, ms=3.8, mec="white", mew=.4)
        print("fig5b", name, "control", np.round(yc, 2).tolist(), "full", round(yf, 2))
    ax.axvline(1080, color=MUTED, lw=.5, ls=(0, (1, 2))); ax.set_xscale("log"); ax.set_xticks(list(n) + [FULL]); ax.set_xticklabels([f"{q:,}".replace(",", " ") for q in n] + ["full\ncube"]); ax.minorticks_off(); ax.set_ylim(0, 8.4); ax.set_xlim(11, 3000)
    ax.annotate("neither localized\nmode is present", (n[0], .25), ha="left", va="bottom", fontsize=6.5, color=INK, xytext=(-3, 0), textcoords="offset points")
    yh = get("high")[0][3]; ax.annotate("mixed with a\nneighboring\nmode", (n[3], yh), xytext=(5, -2), textcoords="offset points", ha="left", va="top", fontsize=6.5, color=INK, linespacing=.95)
    ax.set_xlabel("vacancies retained"); ax.set_ylabel("r.m.s. radius of the light ($a$)"); ax.legend(frameon=False, loc="upper left", handlelength=1.6, borderaxespad=.4, labelspacing=.25); tag(fig, ax, "b")
    save(fig, "fig5")


def sup_bands():
    """Supplement: bands and density of states of the perfect crystal; conductance of 16a cubes at three concentrations."""
    fig = plt.figure(figsize=(W, 2.9)); d = load("bands"); b = fig.add_axes([.07, .16, .30, .78]); c = fig.add_axes([.38, .16, .13, .78])
    every = np.concatenate([np.array(q["f"]) for q in d["bands"]]); g = load("dos"); N = g["N"]; bins = np.arange(0, .8001, .01); h = np.zeros(len(bins) - 1)
    for q in g["grid"]:
        h += q["weight"] * q["mult"] * np.histogram(q["f"], bins)[0]
    dos = h / (N ** 3 * .01); every = np.concatenate([every] + [np.array(q["f"]) for q in g["grid"]])
    e = np.sort(every[(every > .3) & (every < .7)]); i = int(np.argmax(np.diff(e))); lo, hi = float(e[i]), float(e[i + 1])
    for ax in (b, c):
        ax.axhspan(lo, hi, color="#dfe7f1", lw=0, zorder=0); ax.axhline(LEVEL, color=CON, lw=.9, zorder=2); ax.set_ylim(0, .8)
    for q in d["bands"]:
        b.plot([q["s"]] * len(q["f"]), q["f"], ls="none", marker="o", ms=1.3, mfc=INK, mec="none", zorder=3)
    for t in d["ticks"][1:-1]:
        b.axvline(t, color="#b5b5b5", lw=.5, zorder=1)
    b.set_xticks(d["ticks"]); b.set_xticklabels([{"G": "Γ"}.get(p, p) for p in d["path"]]); b.set_xlim(d["ticks"][0], d["ticks"][-1])
    b.tick_params(axis="x", length=0); b.set_ylabel(r"frequency $a/\lambda$")
    v = np.linspace(0, .8, 100); c.plot(8 * np.pi * v ** 2, v, color=MUTED, lw=.8, ls=(0, (3, 2))); c.fill_betweenx((bins[:-1] + bins[1:]) / 2, 0, dos, step="mid", color="#8c8c8c", lw=0)
    c.set_xlim(0, 1.08 * dos.max()); c.set_yticklabels([]); c.set_xlabel("density of states"); tag(fig, b, "a", dx=.058)
    s = load("spectral"); ax = fig.add_axes([.61, .16, .375, .78]); x = np.asarray(s["1|8"]["x"])
    for i, cc in enumerate(("0.75", "1.25", "2.5")):
        col = RAMP(i / 2); k = s[f"{cc}|16"]; mu, se = np.asarray(k["mean"]), np.asarray(k["se"])
        ax.fill_between(x, mu - se, mu + se, color=col, alpha=.25, lw=0); ax.plot(x, mu, color=col, lw=1.2, label=f"$c={float(cc):g}\\%$")
    ax.legend(frameon=False, loc="upper left", ncol=1, handlelength=1.3, borderaxespad=.4); ax.axvline(LEVEL, color=CON, lw=.9, zorder=1)
    ax.set_xlim(x[0], x[-1]); ax.set_ylim(-12.5, 3.8); ax.set_yticks([-12, -8, -4, 0]); ax.set_xticks([.495, .5, .505, .51]); ax.set_xticklabels(["0.495", "0.500", "0.505", "0.510"])
    ax.set_xlabel(r"frequency $a/\lambda$"); ax.set_ylabel(LNG + ", $L=16a$"); tag(fig, ax, "b", dx=.062); save(fig, "figS_bands")


def sup_size():
    """Supplement: <ln g> against size at every concentration; size slope against the density in units of the decay length."""
    d = load("fit"); pts = d["points"]; f = next(v for v in d["fits"] if v["order"] == 3); fig = plt.figure(figsize=(W, 2.8)); c = fig.add_axes([.07, .165, .40, .77])
    size_panel(c, pts, f); cs = sorted({q["c"] for q in pts})
    tag(fig, c, "a")
    xi = decay_length()[0]; X = lambda cc: (16 * cc / 100) ** (1 / 3) * xi; ax = fig.add_axes([.585, .165, .40, .77]); res = []
    for cc in cs:
        q = [w for w in pts if w["c"] == cc]; l = np.log([w["L"] for w in q]); y = np.array([w["mean"] for w in q]); w = 1 / np.array([w["se"] for w in q]) ** 2
        lb = (w * l).sum() / w.sum(); den = (w * (l - lb) ** 2).sum(); res.append((X(cc), (w * (l - lb) * y).sum() / den, 1 / np.sqrt(den)))
    res = np.array(res); ax.axvspan(X(CC[0] - CC[1]), X(CC[0] + CC[1]), color="#e3e3e3", lw=0, zorder=0); zero(ax)
    for xv, lab in ((.24, "Lifshitz model"), (.26, "doped semiconductors")):
        ax.axvline(xv, color=INK, lw=.7, ls=(0, (4, 2)), zorder=1); ax.text(xv + .002, .03, lab, transform=ax.get_xaxis_transform(), rotation=90, va="bottom", ha="left", fontsize=6.5, color=INK)
    ax.errorbar(res[:, 0], res[:, 1], res[:, 2], color=INK, ls="none", marker="o", ms=3.4, mec="white", mew=.4, elinewidth=.8, capsize=0, zorder=3)
    ax.set_xlabel(r"$n^{1/3}\xi$"); ax.set_ylabel(r"d" + LNG + r"/d$\,\ln L$"); ax.set_xlim(.195, .31)
    ax.text(X(CC[0] - CC[1]) - .001, .03, f"transition, {X(CC[0]):.2f}", transform=ax.get_xaxis_transform(), rotation=90, ha="right", va="bottom", color=INK, fontsize=6.5)
    print("figS_size: slopes", np.round(res, 2).tolist()); tag(fig, ax, "b"); save(fig, "figS_size")


def sup_levels():
    """Supplement: ratios of neighbouring level spacings; energy at the source in 24a cubes."""
    fig = plt.figure(figsize=(W, 2.8)); C2, C1 = RAMP(1.), RAMP(.35)
    ax = fig.add_axes([.07, .165, .40, .77]); sp = load("spacing"); r = np.linspace(0, 1, 200); bins = np.linspace(0, 1, 11)
    ax.plot(r, 2 / (1 + r) ** 2, color=INK, lw=.9, label="Poisson, 0.39"); ax.plot(r, 27 / 4 * (r + r * r) / (1 + r + r * r) ** 2.5, color=INK, lw=.9, ls=(0, (4, 2)), label="Wigner (GOE), 0.53")
    for k, mk, lab, off in (("2.0|off", dict(marker="o", mfc=C2, mec="white", mew=.4, ms=4, color=C2), "$c=2\\%$, off the level", -.012), ("1.0|off", dict(marker="s", mfc="white", mec=C1, mew=.9, ms=3.4, color=C1), "$c=1\\%$, off the level", 0),
                            ("1.0|lev", dict(marker="^", mfc=C1, mec="white", mew=.4, ms=4.2, color=C1), "$c=1\\%$, level band", .012)):
        q = np.array(sp[k]["r"]); hh, _ = np.histogram(q, bins, density=True); e = np.sqrt(np.histogram(q, bins)[0]) / (len(q) * .1)
        ax.errorbar((bins[:-1] + bins[1:]) / 2 + off, hh, yerr=e, ls="none", elinewidth=.8, capsize=0, label=f"{lab}: {q.mean():.2f} ({len(q)})", **mk)
    ax.set_xlim(0, 1); ax.set_ylim(0, 2.9); ax.set_xlabel("ratio of neighboring level spacings $r$"); ax.set_ylabel("distribution"); ax.legend(frameon=False, loc="upper right", handlelength=1.6, borderaxespad=.4, labelspacing=.25, title=r"mean $\langle r\rangle$ (number of spacings)", title_fontsize=6.5)
    tag(fig, ax, "a")
    for i, (key, name, box) in enumerate((("onsite2", "$c=2\\%$", [.585, .165, .135, .77]), ("onsite1", "$c=1\\%$", [.735, .165, .25, .77]))):
        ax = fig.add_axes(box); q = load(key)
        for keys, col, lab in ((["0.9905", "1.0215"], LOC, "outer bands"), (["1.006"], CON, "level band")):
            tau = np.array(q[keys[0]]["tau"]); use = (tau >= 1000) & (tau <= tau[-1] - 1500); i0 = int(np.abs(tau - 1000).argmin())
            each = np.array([c for k in keys for c in q[k]["each"]]); each = (each - each[:, [i0]]) / np.log(10)
            for c in each:
                ax.plot(tau[use] / 1e3, c[use], color=col, lw=.3, alpha=.2)
            m = each.mean(0); ax.plot(tau[use] / 1e3, m[use], color=col, lw=1.4, label=lab); print("figS_levels", key, lab, "mean decades at the end", round(float(m[use][-1]), 2), "at", round(float(tau[use][-1])), "periods; sources", len(each))
        ax.set_xlim(1, tau[use][-1] / 1e3); ax.set_ylim(-4.8, 1.2); ax.set_xticks([5, 10, 15] if i == 0 else [10, 20, 30, 40]); ax.text(.94, .94, name, transform=ax.transAxes, ha="right", va="top", color=INK)
        if i == 0:
            ax.set_ylabel("energy at the source (decades)"); tag(fig, ax, "b"); ax.legend(frameon=True, framealpha=.85, edgecolor="none", loc="lower left", handlelength=1.3, borderaxespad=.3, labelspacing=.25, borderpad=.2)
        else:
            ax.set_yticklabels([])
    fig.text(.585 + .40 / 2, .012, r"time ($10^{3}$ periods)", ha="center", va="bottom", fontsize=7); save(fig, "figS_levels")


for n in WHICH:
    with plt.rc_context(MAIN if n != "5" else {}):
        {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5}[n]()
if "--compare" in sys.argv:  # 2% and 1.25% side by side
    fig4cmp()
if "--c075" in sys.argv:  # Fig. 2 with the bins of panel a at 0.75%, the lowest concentration
    fig2(.75, "fig2_c075")
if "--supp" in sys.argv:  # panels of the Supplemental Material
    sup_bands(); sup_size(); sup_levels()
if "--c100" in sys.argv:  # the record of the 24a cubes at 1%: one band at the vacancy level and one on either side
    fig4("analysis/records/figS5_rows.json", ("MW100-D1", 0), (0, 1), "fig4_c100", .56, None, more=(2,), wide=True)
if "--c200" in sys.argv:  # the same figure for the sample at 2%
    fig4(PATHS["rows3d_c200"], ("LD200-D3", 0), (0, 2), "fig4_c200", .66, None)
