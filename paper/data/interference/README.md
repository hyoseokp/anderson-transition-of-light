# Data: role of interference

Data of Section 2.7, Fig. 6, Figs. S10 to S12 and Table S9 of the article. The data of the other figures are in the [folder above](..).

Lengths are in units of the lattice constant *a* (`L` is the side of the cube). `detuning_percent` is the relative distance of the frequency from the resonance frequency of a single vacancy, in percent. That resonance is at a/&lambda; = 0.503, and at 0.50627 with the Hall current (`eta` = 3). The concentration is 1.25% of the rods unless a file says otherwise. `ln_t` is the logarithm of the transmission of the coupled-defect model summed over all channels, `ln_g` that of the dimensionless conductance g = 2&pi;(L/&lambda;)<sup>2</sup>T at normal incidence. `se` is the standard error of the column before it.

| file | content | figures |
|---|---|---|
| `synthetic_field_critical_concentration.csv` | model, critical concentration without and with the synthetic magnetic field (b = 1/a<sup>2</sup>) | 6(a), Table S9 |
| `synthetic_field_map_ln_t.npz` | model, `ln_t` of each cube behind these values; axes: concentration, cube, field, detuning. Empty (NaN) where a concentration is far from the transition and was not calculated | 6(a) |
| `hall_current_transmittance.npz` | FDTD, transmittance `T` of 110 cubes with (`eta` = 3) and without (`eta` = 0) the Hall current at 381 values of a/&lambda;. Rows with the same `L_over_a` and `cube` are the same structure. `periods` is the simulated time in periods of a wave with a/&lambda; = 0.5. A few values at the numerical floor are zero or negative | 6(b), S11 |
| `hall_current_slopes.csv` | FDTD, slope of &lang;ln g&rang; against ln L from 12a to 24a, and rise of &lang;ln g&rang; at 24a when the Hall current is added; ln g averaged over a detuning of &plusmn;0.04% | 6(b), S11 |
| `hall_current_field.npz` | FDTD, intensity at a detuning of -0.64% in the sample shown, `log10_I` with axes `eta`, y, z, x (averaged over cells of side a/2, common scale for both values of `eta`); centers of the removed rods; position of the source | 6(c) |
| `hall_current_sources.csv` | FDTD, volume occupied by the energy beyond 1a from the source, and share of this energy beyond 5a, for all 16 sources; intensity averaged over a detuning of &plusmn;0.04% | text of S10 |
| `dephasing_slopes.csv` | model, slope of &lang;ln t&rang; against ln L from 12a to 24a without and with dephasing (rate 10<sup>-3</sup>) | 6(d) |
| `dephasing_ln_t.npz` | model, `ln_t` of each cube; axes: cube, detuning, dephasing rate. The rates 10<sup>-5</sup> and 10<sup>-4</sup> were calculated at five detunings only (otherwise NaN) | 6(d), S10(c) |
| `synthetic_field_size_dependence.npz` | model, `ln_t` and `ln_g` of each cube; axes: cube, field `field_b` (in 1/a<sup>2</sup>), detuning | S10(a), S10(b) |
| `hall_current_model_same_cubes.npz` | model on the cubes of the FDTD simulations; axes of `ln_t`, `ln_g`: cube, `case`, detuning; of `ln_g_finite_time`: cube, `eta` (0, 3), detuning, `recording_time` in units of the simulated time of FDTD | S11 |
| `dephasing_energy_per_defect.csv` | model, positions of the defects in the cube shown and the share of the energy in each | S12 |
| `dephasing_energy_sources.csv` | model, share of the energy farther than 4a from the source, and number of defects that hold the energy, for 425 sources in 32 cubes of side 24a at a detuning of +1.2% | text of S10 |

The volumes in `hall_current_sources.csv` were calculated on the full grid of the simulation. The same quantity calculated from the cells of side a/2 in `hall_current_field.npz` is larger, by nearly the same factor for both values of `eta`.
