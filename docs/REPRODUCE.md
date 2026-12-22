# Reproducing the figures and tables

This guide lists the specification and the script behind every figure and table of the article and of its Supplemental Material.
All commands are run from the root of the repository. The code and the data are archived as version 1.1.0 at
https://doi.org/10.5281/zenodo.25532920; the videos and the PNG figures are only in this repository. The code here differs from
the archive in comments, messages and the names of a few variables and functions. Two generators of other structures and an option for metal rods, which the article
does not use, are left out, and `analysis/fits.py`, `analysis/np_data/cell.py` and `analysis/pairdet/fig.py` have a small repair each.
The calculations are the same.

## Contents

| path | content |
|---|---|
| `vacancy_fdtd/` | structures (`structures.py`), rasterization (`voxels.py`), transmission (`solver.py`), sources inside the sample (`dipole.py`), three-dimensional records (`movie.py`) |
| `run.py`, `base.json` | command line and default grid |
| `specs/` | one file per set of runs, as used for the article; samples are fixed by the seeds in them |
| `analysis/` | analysis scripts, their results, `figs_np.py` for the figures, `figs_np_small.py` for Figs. 1 to 4 in a compact layout |
| `analysis/data/merged_rows.json` | transmittance and reflectance spectra of every sample of the scaling set; `source` names the run and the case; the part of the run name before the underscore is the name of the specification |
| `analysis/data/fine_rows.json` | the same samples on a fine frequency grid around the vacancy level |
| `analysis/data/control_rows.json` | spectra of the runs of the Supplemental Material that are not in the scaling set |
| `analysis/tight_binding.py` | tight-binding model of the Supplemental Material, output in `tight_binding/` |
| `analysis/records/` | the three-dimensional records cut down to what Figs. 1(b), 4(a) to 4(c), 5(a) and S5 show, and the renderings of Figs. 1(a) and 4(a); `fig4_early_rows.json` is complete for its two bands |
| `tests/` | checks on the CPU |

The figures do not need `fine_rows.json` and `control_rows.json`. On Zenodo these two are in the second file,
`vacancy-anderson-1.1.0-control-data.zip`.

### Units

Lengths are in micrometers, with a lattice constant of 0.5, in the specifications, in `analysis/data/`, in
`analysis/records/` (only `radius` is in units of a) and in `analysis/np_data/dos100_rows.json`, `analysis/arrival_merged.json`
and `analysis/dynamics.json`: L = 4, 6, 8, 12 and 20 are cubes of 8a, 12a, 16a, 24a and 40a. In all other results lengths are
in units of a.

Frequencies near 1 are in 1/micrometer, so that a/lambda is half the number; frequencies near 0.5 are a/lambda itself.
Densities of states are per cubic micrometer and per 1/micrometer in `analysis/thouless/`, and per a^3 and per unit of a/lambda
in `analysis/wide.json`. One optical period is that of a vacuum wavelength of 1 micrometer.

## Use

    # only for the runs marked CUDA, in a fresh environment: PyTorch for CUDA 12
    pip install torch --index-url https://download.pytorch.org/whl/cu126
    # for all runs: TorchFDTD and the other packages
    pip install -r requirements.txt
    # only for the runs marked CUDA: CuPy
    pip install "torchfdtd[cuda-kernels]==1.8.2"
    # a small sample on the CPU, a few seconds of solver time
    python run.py specs/example_cpu.json --out example.json
    # twelve 24a cubes at 2 % vacancies, CUDA
    python run.py specs/t24a.json --out t24a.json
    # one source in one sample, CUDA
    python run.py specs/loc24.json --task LS200-D0:12:0 --out loc24.json
    # the tests on the CPU, several minutes
    python tests/test_simulation.py
    # Figs. 1 to 5
    python analysis/figs_np.py OUTDIR 1 2 3 4 5 --png
    # Figs. 1 to 4, compact
    python analysis/figs_np_small.py OUTDIR/compact 1 2 3 4 --png
    # Figs. S1 (figS_bands), S2 (figS_size), S3 (figS_levels), S5 (fig4_c100)
    python analysis/figs_np.py OUTDIR --supp --c100 --png
    # Fig. S4
    python analysis/pairdet/fig.py analysis/pairdet/fit_R2.5.json OUTDIR/figS_pair
    # the scaling fit of Fig. 2(d)
    python analysis/fits.py OUTDIR 400 main
    # the mobility edges of Fig. 3(c), less than a minute
    python analysis/edges.py analysis/data/merged_rows.json --out edges.json --map analysis/phase.json
    # size of the light spot in the first periods
    python analysis/early_light.py analysis/records/fig4_early_rows.json

The runs marked CUDA need PyTorch built for CUDA 12, because CuPy as installed above does not work with CUDA 13. `torchfdtd doctor`
checks the installation.

A 24a cube has 1.7e8 cells. Its transmission run uses 13 to 14 GB of GPU memory, but TorchFDTD starts a run only with a margin,
when about 21 GB of GPU memory and 61 GB of main memory are free. The run took 3.3 hours at c = 2 % (20,000 periods) and
11 hours at 0.75 % (66,000 periods) on one GH200.

The figures use the font Arial. Without it matplotlib prints warnings and takes DejaVu Sans.

## Which runs enter which figure

`figs_np.py` draws the figures from the results stored in `analysis/`. The results come from

| figure | specifications | scripts in `analysis/` |
|---|---|---|
| 1(a) | | `fig_vacancy3d.py` |
| 1(b) | `vacfix` | `vacancy_profile.py` |
| 1(c) | `dos100`; perfect crystal: see below | `wide.py` |
| 1(d), 2, 3(a)-(c) | those listed in `merge.py` | `spectral.py`, `scaling.py`, `fits.py`, `crossings.py`, `phase.py`, `edges.py`, `wide.py` |
| 3(d) | `mode1` for the density of states, `mode2a`, `mode2b` | `thouless/` |
| 4(a)-(c) | `loc125c`; first pictures of 4(a): `early125` | `figs_np.py`, `early_light.py` |
| 4(d) | `loc16b`, `loc24`, `loc40j` | `half_radius.py` |
| 5(a) | `loc16h` | `figs_np.py` |
| 5(b) | `loc16` (task `LV200-D0:8:0`, first source of the first sample), `ctl2` | `np_data/ctl2_table.py` |

and those of the Supplemental Material from

| table or figure | specifications | results in `analysis/` | scripts in `analysis/` |
|---|---|---|---|
| S1, one vacancy | `vacfix` | `vacancy_profile.json` | `vacancy_profile.py` |
| S2, tight-binding model | | `tight_binding/` | `tight_binding.py` |
| S3, crossings | as Fig. 2 | `crossings.json` | `crossings.py` |
| S4, fits | as Fig. 2 | `fits/` | `fits.py` |
| S5, mobility edges | as Fig. 2 | `edges.json` | `edges.py` |
| S6, line at the vacancy level | as Fig. 2 | `spectral.json` | `spectral.py`, `line_table.py` |
| S7, absorbing layers, vacuum gap, faces of the slab | `fix1a`, `fix1b`, `sym1`, `bnd1a`, `bnd1b`, `bnd1c`, `len0`, `len1c`, `len1d` | `data/control_rows.json`, `data/merged_rows.json` | `paired.py` |
| S8, length of the runs | as Fig. 2 | `arrival_merged.json` | `arrival.py`, `length_table.py` |
| S9, longer runs | `len1a` to `len1e`, `len2`, compared with `len1c`, `len1d`, `bnd1c`, `fix1a`, `fix2a`, `fix2b` | `data/merged_rows.json`, `data/control_rows.json` | `paired.py` |
| S10, grid of a/28 | `g56` | `data/control_rows.json`, `data/merged_rows.json` | `paired.py` |
| lattice displaced on the grid | `scale1`, `scale2a`, `scale2b`, `scale3`, `scale4` | `data/control_rows.json` | `scaling.py` |
| perfect crystal | `perfect` | `data/control_rows.json` | |
| Fig. S1, bands | as Fig. 2 for panel (b) | `np_data/bands.json`, `np_data/dos.json`, `spectral.json` | `np_data/drive.py`, `np_data/dos.py`, `spectral.py` |
| Fig. S2, size dependence | as Fig. 2 | `fits/main.json`, `vacancy_profile.json` | `figs_np.py` |
| Fig. S3, level spacings, energy at the source | `mode2a`, `mode2b` | `thouless/spacing.json`, `np_data/onsite_mode2a.json`, `np_data/onsite_mode2b.json` | `thouless/`, `np_data/onsite.py` |
| Fig. S4, two localized states | `loc125c`, `loc16b`, `pairdet` | `pair/`, `pairdet/` | `pair/`, `pairdet/` |
| Fig. S5, pulse at c = 1 % | `mov100` | `records/figS5_rows.json` | `figs_np.py` |

Four specifications enter no figure or table: `ctl1` (sources in the perfect crystal), `mode3a` (the sources of `mode2a`, with
the light recorded on a plane through the source), `mesh1` (displaced lattices with cells of a/28) and `f64` (displaced lattices
in double precision). The rows of the last two are in `control_rows.json`. The scripts `dynamics.py` (decay rate of the transmitted
pulse, results in `dynamics.json`) and `inside.py` (fall of the intensity with the distance from a source) enter none either.

### Perfect crystal

The density of states and the bands of the perfect crystal come from one unit cell, cut from the slab of `perfect`, with Bloch
boundaries (`np_data/bloch.py`), on the CPU in up to half an hour each:

    python run.py specs/perfect.json --structures-only
    python analysis/np_data/cell.py cell.npz
    # density of states (the last two numbers are the steps and the points per axis)
    python analysis/np_data/dos.py analysis/np_data cell.npz dos.json 16000 10
    # bands (the last three numbers are the steps, the points per segment and the points per axis)
    python analysis/np_data/drive.py analysis/np_data cell.npz bands.json 16000 30 10

### Thouless numbers

The scripts in `thouless/` read complete rows files (see the end of this guide) and build on one another. With a folder S that
has a subfolder `thouless`, the order is

    # density of states, from rows/mode1.json
    python analysis/thouless/dos.py S/thouless/dos.json
    # decay at the source, rows/mode2a.json and rows/mode2b.json
    python analysis/thouless/decay.py S
    # single spectral lines, the same rows
    python analysis/thouless/lines.py S 1e-5
    # Thouless numbers of Fig. 3(d)
    python analysis/thouless/linesum.py S
    # level spacings of Fig. S3
    python analysis/thouless/spacing.py S
    # lines at 16a, rows/loc16b.json
    python analysis/thouless/lines.py S 1e-5 0 loc16b_1220a:2.0
    # 16a against 24a
    python analysis/thouless/size.py S

### Tables S7, S9 and S10

`paired.py` compares two sets sample by sample and prints the change of the mean ln g in the window of the main analysis for every
size that both sets have. A set is given as FILE:CASE, in `control_rows.json` as FILE:CASE:RUN. The cases are named in the
specifications, those of `merged_rows.json` are C075 to C250. Runs that belong to the scaling set are only in
`merged_rows.json`. The entries of the tables are A minus B for these sets (MERGED is `analysis/data/merged_rows.json`, CONTROL is
`analysis/data/control_rows.json`):

| entry | A | B |
|---|---|---|
| S7, 24 to 48 cells, 1 %, 12a and 16a | CONTROL:DB100:bnd1a | CONTROL:DS100:fix1a |
| S7, 24 to 48 cells, 1.5 %, 8a | MERGED:C150 | CONTROL:DS150:sym1 |
| S7, 24 to 48 cells, 2 % | MERGED:C200 | CONTROL:DS200:fix1b |
| S7, gap 2a to 4a, 1 %, 8a and 12a | CONTROL:DC100:bnd1c | CONTROL:DB100:bnd1a |
| S7, gap 2a to 4a, 1 %, 16a | CONTROL:DE100:bnd1c | CONTROL:DB100:bnd1a |
| S7, one plane more, 1.5 %, 8a | MERGED:C150 | CONTROL:DB150:len1c |
| S7, one plane more, 2 %, 8a | MERGED:C200 | CONTROL:DB200:bnd1c |
| S9, 0.75 %, 8a | MERGED:C075 | CONTROL:DM075:len1d |
| S9, 0.75 %, 12a | MERGED:C075 | CONTROL:DL075:len1c |
| S9, 0.75 %, 16a | MERGED:C075 | CONTROL:DS075:fix1a |
| S9, 1 %, 12a | MERGED:C100 | CONTROL:DC100:bnd1c |
| S9, 1 %, 16a | MERGED:C100 | CONTROL:DS100:fix1a |
| S9, 1.1 %, 16a | MERGED:C110 | CONTROL:DS110:fix2a |
| S9, 1.25 %, 16a | MERGED:C125 | CONTROL:DS125:fix1a |
| S9, 1.4 %, 16a | MERGED:C140 | CONTROL:DS140:fix2b |
| S9, 1.5 %, 12a | MERGED:C150 | CONTROL:DB150:len1c |
| S10, 0.75 %, 8a | CONTROL:DG075:g56 | CONTROL:DM075:len1d |
| S10, 0.75 %, 12a | CONTROL:DG075:g56 | CONTROL:DL075:len1c |
| S10, 1, 1.25, 1.5 and 2 % | CONTROL:DG100:g56 to CONTROL:DG200:g56 | MERGED:C100 to MERGED:C200 |

Sizes that are printed but not named here are not in the tables, because the two sets differ there in more than the change that
is tested. The runs of `sym1` at 1.5 %, for example, are much shorter at 12a and 16a (4,000 and 5,400 periods) than those of the
scaling set (10,000 and 10,800). At 16a about a fifth of the energy of a pulse at the vacancy level was still to arrive when they
ended, and their mean ln g is lower by 0.16 +- 0.03.

The band lies at another frequency on the finer grid, so Table S10 needs a window for each set: `--at 0.5126,0.503` at 0.75 %
and `--at 0.5076,0.503` above. For example

    python analysis/paired.py analysis/data/merged_rows.json:C075 analysis/data/control_rows.json:DS075:fix1a
    python analysis/paired.py analysis/data/control_rows.json:DG100:g56 analysis/data/merged_rows.json:C100 --at 0.5076,0.503

### Displaced lattices

The concentration of the transition for displaced lattices, 1.65 %, is that of the second-order fit of (in a Unix shell; elsewhere write the file name in place of `$D`)

    D=analysis/data/control_rows.json
    python analysis/scaling.py --half 0.003 --lo 0.495 --hi 0.525 1.5=DR150:DR=$D:scale1@4,6,8 1.75=DR175:DR=$D:scale1@4,6,8 \
        2=DR200:DR=$D:scale1@4,6,8 2.25=DR225:DR=$D:scale1@4,6,8 2.5=DR250:DR=$D:scale1@4,6,8 3=DR300:DR=$D:scale1@4,6,8

(several minutes with the 200 resamplings that give the interval, seconds with `--boot 0`). The cubes of 24a are in `scale2a`
(1.5 to 2 %), `scale2b` (2.25 to 3 %) and `scale4` (1.25 %), the smaller ones at 1.25 % in `scale3`; with them an item reads
`1.5=DR150:DR=$D:scale1@4,6,8+$D:scale2a@12`. With the cubes of 24a the transition lies between 1.8 and 2.0 %.

### Complete records

The scripts that start from complete rows files expect them as `rows/NAME.json`, written by
`python run.py specs/NAME.json --out rows/NAME.json`. The complete three-dimensional records of our runs (about 0.7 GB)
are not in this repository.
