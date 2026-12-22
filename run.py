"""python run.py specs/NAME.json --out rows.json [--task CASE:L:INDEX ...] [--cpu] [--structures-only]

Writes the samples of the specification to structures/NAME, then solves them (TorchFDTD) and appends one row per
sample to the output file. A file that exists is continued. Lengths are in micrometres, the lattice constant is 0.5.
"""
import argparse
from pathlib import Path

from vacancy_fdtd import jobs, structures
from vacancy_fdtd.io import BASE, read, write

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("spec", type=Path); p.add_argument("--out", type=Path, default=Path("rows.json"))
    p.add_argument("--task", nargs="*"); p.add_argument("--cpu", action="store_true"); p.add_argument("--structures-only", action="store_true")
    a = p.parse_args(); spec = read(a.spec); path = a.spec.resolve()
    if a.cpu:
        spec["grid"]["device"] = "cpu"; path = a.out.resolve().with_suffix(".spec.json"); write(path, spec)
    folder = BASE / spec["cases"][0]["geometry"]; folder.parent.mkdir(parents=True, exist_ok=True)
    if a.task:  # only the samples that are asked for
        want = {tuple(t.split(":")) for t in a.task}; keep = [(c, L, i) for c, L, i in jobs.tasks_of(spec) if (c["id"], str(L), str(i)) in want]
        small = dict(spec, cases=[dict(c, sizes=[L], first=i, count=1) for c, L, i in keep])
    else:
        small = spec
    for name, d in structures.prepare(folder.parent, small).items():
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()})
    if not a.structures_only:
        jobs.run(path, a.out, tasks=a.task)
