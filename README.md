# Anderson transition of light in three-dimensional dielectrics

Hyoseok Park, Department of Physics, Chungnam National University, Daejeon, Republic of Korea

Preprint, data and code. December 28, 2026, not peer reviewed.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25708649.svg)](https://doi.org/10.5281/zenodo.25708649)

**[Read the preprint with its supplement (PDF, 32 pages)](paper/anderson-transition-dielectric-network.pdf)**

What sets the boundary between conduction and localization of light? Rods are removed at random from a silicon diamond network with a complete photonic band gap. The modes bound to the vacancies couple and form a defect band inside the gap. The coupling, calculated from the electromagnetic field of one isolated vacancy, predicts where light in this band conducts. Full-wave FDTD simulations of 852 cubes, with sides of 8 to 32 lattice constants, establish the transition by finite-size scaling.

![Light in a crystal with 1.25% of its rods removed, the bound state of one missing rod, and the map of the transition](paper/figures/fig1.png)

## Results

- **The boundary has the shape of a V.** The critical concentration of vacancies is about 1% at 0.2% from the resonance frequency of a single vacancy and 2.3% at 1.2% from it. Above the tip of the V, two mobility edges enclose the frequencies that conduct.
- **It follows from one vacancy.** The coupled-defect model, built from the field of one vacancy, agrees with the critical concentrations of the FDTD simulations to within 5% at all 16 frequencies.
- **Other ways to cross it.** With the number of defects held fixed, the transition is also driven by the arrangement of the defects, the spatial extent of the bound modes, the spread of their resonance frequencies, or the degree of order in the network. What decides is the competition between coupling and frequency mismatch among neighboring modes.

![Finite-size scaling and the map of the transition](paper/figures/fig2.png)

All results are numerical, for lossless dielectrics.

## Contents of `paper/`

| path | content |
|---|---|
| [`anderson-transition-dielectric-network.pdf`](paper/anderson-transition-dielectric-network.pdf) | article (22 pages) and supplementary information (10 pages) |
| [`figures/`](paper/figures) | the six figures as PNG |
| [`data/`](paper/data) | simulated transmittances, averages, critical concentrations and the data behind the figures, described in [`data/README.md`](paper/data/README.md) |
| [`scaling_fit.py`](paper/scaling_fit.py) | the finite-size scaling fit of the crystal |
| [`model/`](paper/model) | the coupled-defect model, with the tables calculated from the field of one defect |
| [`networks/`](paper/networks) | the bond-switching program and the five networks of side 16*a* |

The rest of the repository is version 1.1.0, made for an earlier manuscript on the same crystal: the FDTD drivers ([`vacancy_fdtd/`](vacancy_fdtd), [`run.py`](run.py)), the specifications of the runs ([`specs/`](specs)), their analysis ([`analysis/`](https://github.com/hyoseokp/anderson-transition-of-light/tree/main/analysis)) and [videos](https://github.com/hyoseokp/anderson-transition-of-light/tree/main/videos). See [its README](docs/README_v1.1.0.md) and [docs/REPRODUCE.md](docs/REPRODUCE.md). Its critical concentration and exponent are averages over a frequency window and are superseded by the preprint. The analysis and the videos of that version are on GitHub only, not in the Zenodo archive.

The raw three-dimensional fields and the time records of the simulations are not included because of their size. Input files for the FDTD runs of the other defect types, TiO<sub>2</sub> and the networks are not included either; their results are in `paper/data/`.

## Use

Python 3.10 or newer with NumPy and SciPy. The fit and the model run on a CPU.

```bash
# scaling fit: 715 averages, nu = 1.51, critical concentration at 16 detunings (a second)
python paper/scaling_fit.py

# ln g of 20 random cubes of side 8a with 1.5% of the rods removed, from the field of one vacancy (seconds)
python paper/model/lib/cubes.py 8 1.5 20 --out cubes.npz --detunings=-0.2,0.2

# an amorphous network of 512 sites (arguments are explained at the top of the file)
g++ -O2 -o switch paper/networks/bond_switching.cpp
./switch 4 4 4 1 -50 1.5 0.8 0.2 600 network.txt
```

The FDTD simulations use [TorchFDTD](https://github.com/hyoseokp/TorchFDTD) and need an NVIDIA GPU.

## Citation

```bibtex
@misc{park2026network,
  author    = {Park, Hyoseok},
  title     = {{Anderson} transition of light in three-dimensional dielectrics},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.25708649}
}
```

The archive of version 1.1.0 is [10.5281/zenodo.25532920](https://doi.org/10.5281/zenodo.25532920) (H. Park and Y. Park).

## Licenses

The code is under the [MIT License](LICENSE) and the data are under [CC BY 4.0](LICENSE-DATA.md). For questions, please open an issue.
