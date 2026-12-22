"""Rows of the table of <ln g> at the vacancy level, per fraction and size, with standard errors of the last digits.

    python analysis/line_table.py spectral.json OUT.tex        (spectral.json from spectral.py)
"""
import sys, json, numpy as np

d = json.load(open(sys.argv[1]))
cs = sorted({k.split("|")[0] for k in d if not k.startswith("slope")}, key=float)
j = int(np.argmin(np.abs(np.asarray(d[f"{cs[0]}|8"]["x"]) - .503)))
with open(sys.argv[2], "w") as f:
    for c in cs:
        f.write(f"${float(c):g}$ & " + " & ".join(f"${d[f'{c}|{s}']['mean'][j]:+.2f}({round(100 * d[f'{c}|{s}']['se'][j]):d})$" for s in (8, 12, 16)) + "\\\\\n")
print(open(sys.argv[2]).read())
