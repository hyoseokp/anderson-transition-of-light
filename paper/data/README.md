# Data

Lengths are in units of the lattice constant *a*. The detuning is the relative distance of the frequency from the defect mode frequency, in percent. Concentrations are the percentage of removed (or replaced) rods. `ln g` is the logarithm of the dimensionless conductance g = 2&pi;(L/&lambda;)<sup>2</sup>T, `se` a standard error. "Maxwell" and "fdtd" in column names both mean the FDTD simulations.

| file | content | figures |
|---|---|---|
| `crystal_cubes.csv` | transmittance T of each of the 852 cubes at 16 values of a/&lambda;, with the random seed | 2 |
| `scaling_points.csv` | the 715 averages used in the scaling fit | 2(e) |
| `critical_concentration_crystal.csv` | critical concentration at 16 detunings, FDTD and model | 2(d), 4(b) |
| `crystal_map.csv`, `crystal_map_low_c.csv` | averages and slopes against size on the grid of concentration and frequency | 2(d) |
| `model_size_dependence.csv` | averages of the model at a detuning of +0.2% up to L = 100a | 4(a) |
| `crystal_fdtd_vs_model.csv` | single cubes, FDTD and model | supplement |
| `coupling_two_vacancies.csv` | coupling of two vacancies against their separation | S1 |
| `positions_edges.csv` | mobility edges while a fraction p of the vacancies is moved from a periodic array to random sites | 5 |
| `size_of_bound_state.csv` | cubes with rods of index 1, 1.5, 2 and 2.5 (`value`) at the same sites | 5 |
| `spread_of_frequencies.csv` | cubes with a spread of the defect mode frequencies (`value`, in percent) | 5 |
| `networks_figure_7a.csv` | the averages at a/&lambda; = 0.514 as plotted, all five networks | 7(a), S9(a) |
| `networks_critical_concentration.csv` | critical concentration at a/&lambda; = 0.514 with its 95% interval | 7(b) |
| `networks_ln_g.csv` | averages for the five networks at the shorter simulated time | 7, S9 |
| `networks_ln_g_double_time.csv`, `networks_ln_g_double_time_additions.csv` | averages at twice the simulated time; the second file holds further concentrations and sizes, at a/&lambda; = 0.510 to 0.518 only | 7, S9 |
| `networks_density_of_states.csv` | density of states of the five networks | 6 |
| `networks_vacancy_levels.csv` | distribution of the defect mode frequencies | 6 |
| `tio2_ln_g.csv`, `tio2_critical_concentration.csv` | rods of index 2.35, FDTD and model | supplement |

In the files `networks_*`, `stage` names the network: `q00` is the crystal, `b75`, `b50` and `b25` are the intermediate networks with a {111} Bragg intensity of 0.76, 0.51 and 0.27 of the crystal, and `am` is the amorphous network. `clipped_share` is the share of transmittances at the numerical floor. `run_length` is 1 for the shorter and 2 for the doubled simulated time. The figure uses the doubled time wherever it was simulated.
