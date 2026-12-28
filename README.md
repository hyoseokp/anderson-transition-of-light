# Anderson transition of light in a three-dimensional dielectric network

Hyoseok Park, Department of Physics, Chungnam National University, Daejeon, Republic of Korea

Preprint, data and code. December 28, 2026, not peer reviewed.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25708649.svg)](https://doi.org/10.5281/zenodo.25708649)

**[Read the preprint with its supplement (PDF, 37 pages)](paper/anderson-transition-dielectric-network.pdf)**

Rods are removed at random from a silicon diamond network with a complete photonic band gap. Each missing rod binds light at its site, and the overlapping bound states form a defect band inside the gap. Finite-size scaling of full-wave FDTD simulations of 852 cubes, with sides of 8 to 32 lattice constants, shows where localized light in this band begins to conduct.

![Light in a crystal with 1.25% of its rods removed, the bound state of one missing rod, and the map of the transition](paper/figures/fig1.png)

## Results

- **The transition.** The critical concentration of missing rods depends on frequency and has the shape of a V. It is about 1% at 0.2% from the frequency of a single vacancy and 2.3% at 1.2% from it. One scaling curve describes all sizes, concentrations and frequencies, with an exponent of 1.51.
- **Its position follows from one missing rod.** The field of a single vacancy determines all couplings between vacancies. A model built from this field gives the critical concentrations within 5% of the simulations.
- **What decides.** Light conducts when the coupling between neighboring bound states exceeds their frequency difference. The transition can therefore also be crossed by changing the positions of the defects, the size of the bound states, the spread of their frequencies, or the disorder of the network from crystal to amorphous.

![Finite-size scaling and the map of the transition](paper/figures/fig2.png)

All results are numerical, for lossless dielectrics.

## Contents of `paper/`

| path | content |
|---|---|
| [`anderson-transition-dielectric-network.pdf`](paper/anderson-transition-dielectric-network.pdf) | article (21 pages) and supplementary material (16 pages) |
| [`figures/`](paper/figures) | the eight figures as PNG |
| [`data/`](paper/data) | simulated transmittances, averages and critical concentrations, described in [`data/README.md`](paper/data/README.md) |
| [`scaling_fit.py`](paper/scaling_fit.py) | the finite-size scaling fit of the crystal |
| [`model/`](paper/model) | the model of coupled defects, with the tables calculated from the field of one defect |
| [`networks/`](paper/networks) | the bond-switching program and the five networks of side 16*a* |

The rest of the repository is version 1.1.0, made for an earlier manuscript on the same crystal: the FDTD drivers ([`vacancy_fdtd/`](vacancy_fdtd), [`run.py`](run.py)), the specifications of the runs ([`specs/`](specs)), their analysis ([`analysis/`](analysis)) and [videos](videos). See [its README](docs/README_v1.1.0.md) and [docs/REPRODUCE.md](docs/REPRODUCE.md). Its critical concentration and exponent are averages over a frequency window and are superseded by the preprint.

The raw three-dimensional fields and the time records of the simulations are not included because of their size.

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
  title     = {{Anderson} transition of light in a three-dimensional dielectric network},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.25708649}
}
```

The archive of version 1.1.0 is [10.5281/zenodo.25532920](https://doi.org/10.5281/zenodo.25532920) (H. Park and Y. Park).

## Licenses

The code is under the [MIT License](LICENSE) and the data are under [CC BY 4.0](LICENSE-DATA.md). For questions, please open an issue.
