"""Rows of the table of run lengths: periods and the part of the transmitted energy still to come, per fraction and size.

    python analysis/length_table.py arrival.json OUT.tex        (arrival.json from arrival.py on the merged rows)
"""
import sys, json

a = {(r["case"], r["L"]): r for r in json.load(open(sys.argv[1]))}
sizes = sorted({L for _, L in a})
with open(sys.argv[2], "w") as f:
    for case in sorted({c for c, _ in a}):
        cells = [f"${a[case, L]['periods']:,.0f}$ (${100 * a[case, L]['to_come']:.1f}$)".replace(",", r"\,") if (case, L) in a else "" for L in sizes]
        f.write(f"${int(case[1:]) / 100:g}$ & " + " & ".join(cells) + "\\\\\n")
print(open(sys.argv[2]).read())
