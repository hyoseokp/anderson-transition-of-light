"""One rows file for the analysis: the runs that make up the final set, renamed to one family per fraction.

    python analysis/merge.py OUT.json        (run from the repository root)

SOURCES lists, per fraction in percent, (run, family, sizes in micrometres); a run that is missing is reported and
left out. Every run here has absorbing layers of 48 cells and the slab cut -L/2 <= z < L/2. At 0.75% and 1.0% the longest runs are
used (len1e, len1a): there a run of 10,800 periods at 16a read <ln g> too high by 0.17 +- 0.09 and 0.07 +- 0.05. A row keeps where it
came from in "source". Later entries never overwrite earlier ones.
"""
import json, sys, os

SOURCES = {
    0.75: [("len1e_1220a", "DN075", (4, 6)), ("len1a_1220a", "DL075", (8,)), ("t24e_1221a", "DT075", (12,))],
    0.9: [("len2_1220a", "DL090", (4, 6, 8)), ("t24f_1221a", "DT090", (12,))],
    1.0: [("len1d_1220a", "DM100", (4,)), ("len1c_1220a", "DL100", (6,)), ("len1a_1220a", "DL100", (8,)), ("len2_1220a", "DL100", (8,)),
          ("t24d_1220a", "DT100", (12,))],
    1.1: [("len1d_1220a", "DM110", (4,)), ("len1c_1220a", "DL110", (6,)), ("len1b_1220a", "DL110", (8,))],
    1.2: [("len2_1220a", "DL120", (4, 6, 8))],
    1.25: [("len1d_1220a", "DM125", (4,)), ("len1c_1220a", "DL125", (6,)), ("len1b_1220a", "DL125", (8,)), ("t24c_1220a", "DT125", (12,))],
    1.3: [("len2_1220a", "DL130", (4, 6, 8))],
    1.4: [("len1d_1220a", "DM140", (4,)), ("len1c_1220a", "DL140", (6,)), ("len1b_1220a", "DL140", (8,))],
    1.5: [("len1d_1220a", "DM150", (4,)), ("len1e_1220a", "DN150", (6,)), ("bnd1b_1220a", "DB150", (8,)), ("len1c_1220a", "DB150b", (8,)),
          ("t24b_1220a", "DT150", (12,))],
    1.75: [("len1d_1220a", "DM175", (4, 6, 8))],
    2.0: [("len1d_1220a", "DM200", (4,)), ("bnd1c_1220a", "DB200", (6, 8)), ("t24a_1220a", "DT200", (12,))],
    2.5: [("len1d_1220a", "DM250", (4, 6, 8))],
}


def name(c):
    return f"C{round(c * 100):03d}"


def rows_of(run):
    for p in (f"rows/{run.split('_')[0]}.json", f"analysis/data/{run}_rows.json"):
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8"))["rows"]


if __name__ == "__main__":
    out, seen = [], set()
    for c, parts in SOURCES.items():
        for run, fam, sizes in parts:
            rows = rows_of(run)
            if rows is None:
                print(f"missing: {run} ({fam})"); continue
            for r in rows:
                key = (c, r["L"], r["index"])
                if r["case"] == fam and r["L"] in sizes and key not in seen:
                    seen.add(key); out.append(dict(r, case=name(c), source=f"{run}:{fam}"))
    json.dump(dict(rows=out), open(sys.argv[1], "w"))
    for c in SOURCES:
        print(name(c), {2 * L: sum(1 for k in seen if k[0] == c and k[1] == L) for L in (4, 6, 8, 12)})
