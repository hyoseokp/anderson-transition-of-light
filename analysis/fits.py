"""Scaling fits of the fixed-lattice set for the windows and selections of the Supplemental Material.

    python analysis/fits.py OUTDIR [boot] [keys]        (run from the repository root, after merge.py)

Writes one JSON per variant (scaling.py --out) and fits.tex, the body of the table of fits.
"""
import sys, json, subprocess, pathlib

ROWS = "analysis/data/merged_rows.json"  # written by merge.py; one family per fraction
NESTED = (0.75, 0.9, 1, 1.25, 1.5, 1.75, 2, 2.5)  # fractions whose vacancies are nested (seed name DJ)
SETS = {c: f"C{round(c * 100):03d}" + (":DJ" if c in NESTED else "") for c in (0.75, 0.9, 1, 1.1, 1.2, 1.25, 1.3, 1.4, 1.5, 1.75, 2, 2.5)}
VARIANTS = [  # window in the table, selection in the table, key, scaling.py options, fractions kept, sizes (um)
    ("$0.0005$--$0.002$", "all", "main", ["--half", "0.002", "--skip", "0.0001"], None, "4,6,8,12"),
    ("$0.0005$--$0.001$", "all", "inner", ["--half", "0.001", "--skip", "0.0001"], None, "4,6,8,12"),
    ("$0.0015$--$0.002$", "all", "ring", ["--half", "0.002", "--skip", "0.0011"], None, "4,6,8,12"),
    ("$0.0025$--$0.003$", "all", "flank", ["--half", "0.003", "--skip", "0.0021"], None, "4,6,8,12"),
    ("$0$--$0.002$", "all", "with_line", ["--half", "0.002"], None, "4,6,8,12"),
    ("$0.001$--$0.002$", "all", "outer", ["--half", "0.002", "--skip", "0.0006"], None, "4,6,8,12"),
    ("$0.0005$--$0.003$", "all", "wide", ["--half", "0.003", "--skip", "0.0001"], None, "4,6,8,12"),
    ("$0.0005$--$0.002$", "$1\\le c\\le2$", "near", ["--half", "0.002", "--skip", "0.0001"], (1, 2), "4,6,8,12"),
    ("$0.0005$--$0.002$", "$L\\le16a$", "no24", ["--half", "0.002", "--skip", "0.0001"], None, "4,6,8"),
    ("$0.0005$--$0.002$", "$L\\ge12a$", "large", ["--half", "0.002", "--skip", "0.0001"], None, "6,8,12"),
]
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
boot = sys.argv[2] if len(sys.argv) > 2 else "400"
only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
lines = []
for _, _, key, opts, keep, sizes in VARIANTS:
    if only and key not in only:
        continue
    have = {r["case"] for r in json.load(open(ROWS, encoding="utf-8"))["rows"]}
    items = [f"{c:g}={fam}={ROWS}@{sizes}" for c, fam in SETS.items() if fam.split(":")[0] in have and (not keep or keep[0] <= c <= keep[1])]
    r = subprocess.run([sys.executable, "analysis/scaling.py", "--at", "0.503", "--boot", boot, "--out", str(out / f"{key}.json"), *opts, *items],
                       capture_output=True, text=True, encoding="utf-8")
    (out / f"{key}.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
    if r.returncode:
        sys.exit(r.stderr)
    print(key, "done", flush=True)
for window, sel, key, *_ in VARIANTS:
    f = out / f"{key}.json"
    if not f.exists():
        continue
    for fit in json.load(open(f, encoding="utf-8"))["fits"]:
        if fit["order"] in (2, 3) and (key == "main" or fit["order"] == 3):
            lines.append(f"{window} & {sel} & {fit['order']} & {fit['cc']:.2f} ({fit['cc_ci'][0]:.2f}--{fit['cc_ci'][1]:.2f}) & {fit['nu']:.2f} ({fit['nu_ci'][0]:.2f}--{fit['nu_ci'][1]:.2f}) & {fit['chi2']:.1f}/{fit['dof']}\\\\")
(out / "fits.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
