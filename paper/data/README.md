# Data

The last column of the table gives the figures of the article that show the data.

Lengths are in units of the lattice constant *a*. The detuning is the relative distance of the frequency from the resonance frequency of a single vacancy (a/&lambda; = 0.503), in percent. Concentrations are the percentage of removed (or replaced) rods. `ln g` is the logarithm of the dimensionless conductance g = 2&pi;(L/&lambda;)<sup>2</sup>T, `se` a standard error. "Maxwell" and "fdtd" in column names both mean the FDTD simulations.

| file | content | figures |
|---|---|---|
| `field_missing_rod.npz`, `field_rod_index_2p5.npz` | intensity `I` of the mode bound to one missing rod and to one rod of index 2.5, on a grid of spacing `h` (in *a*); `mid` is the center of the missing rod | 1(e), 4(e) |
| `vacancy_intensity_profile.csv` | intensity against distance from the vacancy | 1(f) |
| `crystal_bands.csv`, `crystal_density_of_states.csv` | bands along X-L-Gamma-X-K and density of states of the perfect crystal (states in the units of the figure) * | 1(d) |
| `defect_band_density_of_states.csv` | density of states of the defect band from the coupled-defect model at each concentration | 1(g), 2(a), 2(g) |
| `critical_concentration_crystal.csv` | critical concentration at 16 detunings, FDTD and model | 1(c), 2(d), S2(d), Table S2 |
| `crystal_cubes.csv` | transmittance T of each of the 852 cubes at 16 values of a/&lambda;, with the random seed | 2, S3 |
| `scaling_points.csv` | the 715 averages used in the scaling fit | 2(b), (c), (e), S3, Table S3 |
| `crystal_map.csv`, `crystal_map_low_c.csv` | averages and slopes against size on the grid of concentration and frequency | 2(d), 2(f) |
| `model_size_dependence.csv` | averages of the model at a detuning of +0.2% up to L = 100a | 2(e) |
| `pulse_projection_detuning_-1.2.npz`, `pulse_projection_detuning_0.npz` | pictures of the light inside a cube of 16a at the four `times` (periods): largest intensity along the line of sight, logarithmic scale from 0 (10<sup>-3</sup>) to 1 | 3(a) |
| `pulse_energy_left.csv`, `pulse_energy_beyond_4a.csv` | energy left in the cube, and energy farther than 4a from the source, for eight sources * | 3(b), 3(c) |
| `pulse_half_energy_radius.csv` | radius that holds half of the energy left | 3(d) |
| `positions_phase_map.npz` | mobility edges of the model (`edge_low`, `edge_high`, detuning in percent) against `ln_c` (c in percent) and the fraction `p` moved | 4(b) |
| `positions_edges.csv` | mobility edges while a fraction p of the vacancies is moved from a periodic array to random sites | 4(c), Table S7 |
| `positions_ln_g.csv` | FDTD, ln g of each cube at 35 frequencies for four values of p | 4(d) |
| `size_of_bound_state.csv` | rods of index 1, 1.5, 2 and 2.5 (`value`) at the same sites | 4(f), S7(a) |
| `spread_of_frequencies.csv` | cubes with a spread of the resonance frequencies (`value`, in percent) | 4(g), S7(b) |
| `networks_density_of_states.csv` | density of states of the five networks | 5(b), S8(d) |
| `networks_figure_5c.csv` | the averages at a/&lambda; = 0.514 as plotted, all five networks | 5(c), S9(a) |
| `networks_critical_concentration.csv` | critical concentration at a/&lambda; = 0.514 with its 95% interval | 5(d), Table S8 |
| `networks_vacancy_levels.csv` | distribution of the resonance frequencies of single vacancies | 5(e) |
| `networks_ln_g.csv` | averages for the five networks at the shorter simulated time | 5, S9 |
| `networks_ln_g_double_time.csv`, `networks_ln_g_double_time_additions.csv` | averages at twice the simulated time; the second file holds further concentrations and sizes, at a/&lambda; = 0.510 to 0.518 only | 5, S9 |
| `coupling_two_vacancies.csv` | coupling of two vacancies against their separation | S1 |
| `crystal_fdtd_vs_model.csv` | single cubes, FDTD and model | S2 |
| `correction_to_scaling.csv` | fits with a correction term of fixed exponent `y`: change of the critical concentration relative to the fit without the term, and largest deviation between model and FDTD | Table S4 |
| `tio2_ln_g.csv`, `tio2_critical_concentration.csv` | rods of index 2.35, FDTD and model | S4, Table S5 |

\* Values read from the vector graphics of the figure, not from the original output of the calculation.

The data of Section 2.7, Fig. 6, Figs. S10 to S12 and Table S9 are in [`interference/`](interference). The structures of Fig. 5(a) are in `../networks/networks_16a.npz`. Figures 7 and S14 are sketches. The FDTD slopes of Fig. S15(b) follow from `scaling_points.csv`. Data of Figs. 1(a), 1(b), S5, S6, S8(a) to S8(c), S9(b) and S13 are not included.

In the files `networks_*`, `stage` names the network: `q00` is the crystal, `b75`, `b50` and `b25` are the intermediate networks with a {111} Bragg intensity of 0.76, 0.51 and 0.27 of the crystal, and `am` is the amorphous network. `clipped_share` is the share of transmittances at the numerical floor. `run_length` is 1 for the shorter and 2 for the doubled simulated time. The figure uses the doubled time wherever it was simulated.
