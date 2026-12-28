> This is the README of version 1.1.0 (December 23, 2026), for the earlier manuscript "Three-dimensional Anderson transition of light in a doped photonic crystal". Its critical concentration and exponent, averages over a frequency window, are superseded by the preprint in [`paper/`](../paper).

# Three-dimensional Anderson transition of light in a doped photonic crystal

Code, data and videos for the article of this title by Hyoseok Park and Yeonsang Park, Department of Physics, Chungnam National University, Daejeon, Republic of Korea (manuscript, December 2026, not yet published).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25532920.svg)](https://doi.org/10.5281/zenodo.25532920)

In a three-dimensional photonic crystal made of dielectric rods, light with a frequency near the middle of the band gap changes from localized to conducting when about 1.1% of the rods are removed at random. We find this by solving the vector Maxwell equations numerically, for frequencies close to that of the light bound to a single missing rod (a vacancy). With fewer rods missing this light stays around its source, except in a very narrow spectral line at the vacancy frequency. With more it spreads through the crystal, while light farther from the vacancy frequency stays localized. Each of the videos below shows both behaviors in one sample.

The critical concentration is close to the 1.25% that Lifshitz's model of impurity conduction predicts for identical vacancies from the decay length of the light bound to one of them. An Anderson transition is recognized by a conductance that falls with the size of the sample on one side and grows on the other. To our knowledge, this had not been demonstrated before for light in a lossless dielectric in three dimensions. Our demonstration is numerical, not experimental.

## Videos

Each video follows one short pulse, emitted at a point inside a cube of the crystal (dark dot, hidden where the light is bright). The left half shows its light in a narrow frequency band in which light is localized, the right half in a band at the vacancy frequency in which it is conducting (labeled "Diffusive"). Lengths are in units of the cubic lattice constant *a*, frequencies are given as *a*/&lambda;, and a period is that of light with the vacuum wavelength &lambda; = 2*a*. Click a picture for the MP4 file.

[![Light of one pulse in a cube of side 16a: the localized light stays around the source, the conducting light fills the cube and leaves it](../videos/localized_vs_diffusive_16a.gif)](../videos/localized_vs_diffusive_16a.mp4)

Cube of side 16*a* with a vacancy concentration (fraction of missing rods) *c* = 1.25%, bands at *a*/&lambda; = 0.4970 (left) and 0.5030 (right). After 39,000 periods the r.m.s. radius of the localized light about its center of gravity is 2.1*a*, and 94% of its energy is left. The conducting light has filled the cube and leaked out, with 0.03% left.

[![Light of one pulse in a cube of side 24a: the localized light keeps its size, the conducting light spreads over the cube](../videos/localized_vs_diffusive_24a.gif)](../videos/localized_vs_diffusive_24a.mp4)

Cube of side 24*a*, *c* = 1%, bands at *a*/&lambda; = 0.5000 and 0.5030. At this concentration, just below the transition, only light in a narrow spectral line at the vacancy frequency is conducting. The localized band lies 0.6% below this line. After 44,000 periods the r.m.s. radii are 1.8*a* and 11.9*a* (12*a* if spread evenly), with 99% and 5% of the energy left.

[![Light of one pulse in a cube of side 40a: most of the localized light stays near the source, the conducting light is scattered over the cube](../videos/localized_vs_diffusive_40a.gif)](../videos/localized_vs_diffusive_40a.mp4)

Cube of side 40*a*, *c* = 2%, bands at *a*/&lambda; = 0.4953 and 0.5030. After 14,500 periods the smallest sphere that holds half of the light has a radius of 3.6*a* in the localized band and 16.9*a* in the conducting band (19.7*a* if spread evenly), with 94% and 45% of the energy left. This is the third of four such cubes ("Sample 3" in the picture). In three of them, this one included, the outer part of the localized light still spreads slowly after 8,000 periods. In this cube about a fifth of the localized light ends up in a second spot, 9*a* from the source.

The color is the logarithm of the intensity over 3 decades (3.5 in the last video), on one scale for each half. The energy left is relative to its value after 1,000 periods. Selecting a narrow band stretches the pulse to a few hundred periods, so the conducting light has already spread over a few lattice constants in the first frames. The videos show samples in which localization is especially clear. In others the localized light extends further or leaves the cube faster, as can be seen in Fig. 4 below.

## The article in brief

The crystal is a network of lossless rods of refractive index 3.6 that join the sites of a diamond lattice and fill nominally 28% of the volume. It has a complete band gap from *a*/&lambda; = 0.434 to 0.571. A single vacancy binds light at *a*/&lambda; = 0.503, almost in the middle of the gap, and the field decays with a length &xi; = 0.41*a*. Many vacancies at random positions form an impurity band around this vacancy frequency, as donors do in a doped semiconductor.

![Diamond network with removed rods, intensity around one vacancy, density of states, and map of the transmission](../figures/fig1.png)

Fig. 1. The crystal with 1% of its rods removed (a, red), the light bound to a single vacancy (b), and the impurity band in the density of states (c) and in transmission (d).

To tell localized from conducting states we compute the transmittance *T* of cubes of side *L* = 8*a*, 12*a*, 16*a* and 24*a* by the finite-difference time-domain (FDTD) method, with periodic boundaries in the two transverse directions. The dimensionless conductance is *g* = *NT*, where *N* = 2&pi;*L*<sup>2</sup>/&lambda;<sup>2</sup> is the number of propagating modes in vacuum, of both polarizations, for a face of the cube. If *g* falls with *L* the states are localized, and if it grows they are conducting. We average ln *g* over 20 samples of each size and concentration (12 for 24*a*, which we calculated at six of the twelve concentrations) and over frequencies that differ from the vacancy frequency by 0.1% to 0.4%.

![Conductance against frequency, vacancy concentration, sample size and scaling variable](../figures/fig2.png)

Fig. 2. ln *g* near the vacancy frequency at *c* = 0.9% (a), and its average over the shaded frequencies against concentration (b), size (c) and the scaling variable (d), where the data for all sizes follow one curve.

The curves for the four sizes cross at the critical concentration *c*<sub>c</sub> = (1.1 &plusmn; 0.1)%, below which *g* falls with *L* and above which it grows. The density *n*<sub>c</sub> of vacancies at this point gives *n*<sub>c</sub><sup>1/3</sup>&xi; = 0.23 &plusmn; 0.01, against 0.24 in Lifshitz's model and 0.26 in doped semiconductors. The vacancies are then about 1.8*a* apart, more than four times &xi;, and are coupled only by the tails of their fields. Exactly at the vacancy frequency *g* grows with *L* already below *c*<sub>c</sub>. We attribute this narrow conducting line, which the second video shows on the right, to the vacancies being identical.

Two mobility edges, one on each side of the vacancy frequency, separate the conducting states from the localized ones. The conducting interval between them widens with concentration, to 2.3% of the vacancy frequency at *c* of about 2.3%. At the frequencies averaged in Fig. 2 conduction sets in at concentrations between 0.9% and 1.3%, of which *c*<sub>c</sub> is an average. The two bands of the first video, and those of the third, lie on either side of the lower edge.

![Conductance spectra at two concentrations, map of the size dependence with the mobility edges, and Thouless number](../figures/fig3.png)

Fig. 3. ln *g* for the four sizes at *c* = 1% (a) and 2% (b), the map of its size dependence from 8*a* to 16*a* with the mobility edges (c, blue where *g* grows with *L* and red where it falls), and the Thouless number in cubes of 24*a* (d).

The Thouless number, the width of the levels excited by sources inside the cube divided by their spacing, gives a check that does not use the transmission. For conducting states one expects a value of order one or larger. The median exceeds one near the vacancy frequency at *c* = 2%. At 1% its largest value is 0.6, also near the vacancy frequency.

![Pictures of the light at four times, energy left in the cube, radius of the light, and its dependence on the size of the cube](../figures/fig4.png)

Fig. 4. A pulse from another source in the sample of the first video, at four times (a, with the energy relative to its maximum), the energy left (b) and the r.m.s. radius (c) for two sources in each of four samples at *c* = 1.25%, and the radius of the smallest sphere that holds half of the light in cubes of three sizes at *c* = 2% (d). The first pictures in (a), at 20 periods, were calculated with broader bands, for which the pulse is shorter than in the video. In (b) to (d) localized light is red and conducting light blue.

At *c* = 1.25% the decays differ widely from source to source. After 39,000 periods, however, the localized light of each of the eight pulses has kept a larger part of its energy at 1,000 periods (0.9% or more) than the conducting light of any of them (0.2% or less). At *c* = 2% the sphere that holds half of the light grows in the conducting band when the side of the cube increases from 16*a* to 40*a*, whereas its radius stays below 6*a* in the localized band. Putting back the missing rods outside a sphere around two localized modes shows that these are not resonances of a few neighboring vacancies ([Fig. 5](../figures/fig5.png)).

With cubes up to 24*a* the critical exponent is less certain than *c*<sub>c</sub>. It is 1.18 in the fit of Fig. 2(d), lies between 1.1 and 1.6 for other selections of the data within 0.4% of the vacancy frequency, and is 2.4 at 0.5% to 0.6% from it. Pulses were calculated for a few samples only. In an experiment the vacancies would not be identical. When we displace the lattice on the numerical grid, which spreads their frequencies, the conducting line at the vacancy frequency disappears and the transition moves to higher concentrations, to 1.65% for cubes up to 16*a* and to between 1.8% and 2.0% when those of 24*a* are included.

## Using the code and the data

Python 3.10 or newer is needed.

```bash
git clone https://github.com/hyoseokp/anderson-transition-of-light.git
cd anderson-transition-of-light
pip install -r requirements.txt
```

The solver is [TorchFDTD](https://github.com/hyoseokp/TorchFDTD), our open FDTD package in PyTorch. `run.py` accepts only version 1.8.2, which `requirements.txt` installs. The commands marked CUDA below also need an NVIDIA GPU, PyTorch built for CUDA 12, and CuPy. For them, use a fresh Python environment and run these lines instead of the last line above, because pip does not replace a PyTorch that is already installed:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip install "torchfdtd[cuda-kernels]==1.8.2"
torchfdtd doctor    # checks the installation
```

The main commands are:

```bash
# a small sample on the CPU, a few seconds of solver time
python run.py specs/example_cpu.json --out example.json

# Figs. 1 to 5 from the stored results, written to the folder out as PDF and PNG
python analysis/figs_np.py out 1 2 3 4 5 --png

# transmission of twelve 24a cubes at c = 2%, 3.3 hours each on a GH200 (CUDA)
# with --task DT200:12:0 only the first of them
python run.py specs/t24a.json --out t24a.json

# pulse from one source in the first of these cubes (CUDA)
python run.py specs/loc24.json --task LS200-D0:12:0 --out loc24.json
```

The CPU example ends with the line `V-L01-0000: ... mean ln T -5.29, fill 0.213`. The coarse grid of this example lowers the filling fraction. A PyTorch warning about a non-writable array is harmless.

The specifications in `specs/` fix the structure, the grid and the random seeds, so that the same samples are generated again. `--task CASE:L:INDEX` selects a single run, with `L` in micrometers (12 for a side of 24*a*). In the transmission runs INDEX is the number of the sample. In the pulse runs, such as those of `loc24.json`, CASE fixes the sample and INDEX is the number of the source. Samples that are already in the output file are skipped, so an interrupted run can be continued.

One 24*a* cube has 1.7 &times; 10<sup>8</sup> cells. Its transmission run uses 13 to 14 GB of GPU memory, but TorchFDTD starts a run only with a margin, when about 21 GB of GPU memory and 61 GB of main memory are free. The run took 3.3 hours at *c* = 2% and 11 hours at 0.75%, where the light needs longer to leave, on an NVIDIA GH200. The whole study took about 2,400 GPU hours.

The spectra of all samples of the scaling analysis are in `analysis/data/merged_rows.json`, as transmittance `T` and reflectance `R` against `x` = 1/&lambda;. Lengths there and in `specs/` are in micrometers with *a* = 0.5, so that `L` = 12 is a cube of side 24*a* and *a*/&lambda; is half of `x`.

[docs/REPRODUCE.md](REPRODUCE.md) lists the specification and the script behind every figure and table of the article and its Supplemental Material.

## Contents

| path | content |
|---|---|
| [`videos/`](../videos) | the three videos as GIF and MP4 |
| [`figures/`](../figures) | Figs. 1 to 5 of the article as PNG |
| [`docs/REPRODUCE.md`](REPRODUCE.md) | guide to the figures and tables |
| [`run.py`](../run.py), [`base.json`](../base.json) | command line and default grid |
| [`vacancy_fdtd/`](../vacancy_fdtd) | structures, transmission, sources inside the sample, three-dimensional records |
| [`specs/`](../specs) | specifications of all runs |
| [`analysis/`](../analysis) | analysis and figure scripts with their results, the spectra (`data/`) and the parts of the three-dimensional records that appear in the figures (`records/`) |
| [`tests/`](../tests) | checks on the CPU, `python tests/test_simulation.py` (several minutes) |

The code and the data are also archived on [Zenodo](https://doi.org/10.5281/zenodo.25532920) (version 1.1.0). The videos and the PNG figures are only here. The complete three-dimensional field records behind the videos (about 0.3 GB) are available from the authors on request. For questions, please open an issue.

## Citation

If you use the code or the data, please cite the article and the archive ([CITATION.cff](../CITATION.cff)).

```bibtex
@unpublished{park2026anderson,
  author = {Park, Hyoseok and Park, Yeonsang},
  title  = {Three-dimensional {Anderson} transition of light in a doped photonic crystal},
  note   = {Manuscript},
  year   = {2026}
}

@misc{park2026archive,
  author    = {Park, Hyoseok and Park, Yeonsang},
  title     = {Three-dimensional {Anderson} transition of light in a doped photonic crystal: code and figure data},
  publisher = {Zenodo},
  version   = {1.1.0},
  year      = {2026},
  doi       = {10.5281/zenodo.25532920}
}
```

## Licenses

The code is under the [MIT License](../LICENSE) and the data are under [CC BY 4.0](../LICENSE-DATA.md). The figures in `figures/` and the videos are copyright of the authors. Please ask before you reuse them.
