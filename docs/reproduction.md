# Reproducing the revised AG-RaNN experiments

Run `startup` from the repository root in MATLAB. The numbering below follows
the revised manuscript. Earlier releases used four example numbers. The
dispatcher accepts the old keys for existing calls, and the original folder
names are retained. Use the example numbers below for new calls.

## Inspect the recorded results

```matlab
startup
addpath('tests')
test_paper_results
run_experiment('example2_plot', [], fullfile(pwd,'results','reference','figure15.csv'))
[ensembleError,meanSolution,meanError] = run_experiment('example5_average', ...
    fullfile(pwd,'results','reference','allen_cahn_ensemble.mat'));
```

These commands check the supplied numerical records, redraw Figure 15 and
redraw Figures 23 and 24. To train the models, use the drivers below.
Generated files go to `results/` and `figures/generated/`. The reference
records stay separate.

## Tables

For a computational table, call `reproduce_table(n)`. The parameter tables
point to the drivers that consume the parameters.

| Table | Computation or configuration | Output under `results/` or implementation |
|---|---|---|
| 1 | Poisson, Cases 1–7 | `example1_poisson` and `revised/afcm` in `experiments/` |
| 2 | 1-D Poisson, six growth stages | `example1_poisson_case1/table02.csv` |
| 3 | Sharp transition, four second-layer fits | `example1_poisson_case2/table03.csv` |
| 4 | Paired Gaussian scales and gradient, seeds 1–5 | `poisson_sensitivity/sensitivity.csv` |
| 5 | Uniform P1, P2, P3 and adaptive P1, external iFEM | `ifem/table_05.csv` |
| 6 | Oscillatory Poisson, seven growth stages | `example1_poisson_case3/table06.csv` |
| 7 | Poisson time breakdown | `timings/table_07.csv` |
| 8 | Three-dimensional Poisson, nine width pairs | `example1_poisson_case4/table08.csv` |
| 9 | Three peak configurations, seeds 1–20 | `peaks_seeds/summary.csv` |
| 10 | Two peaks and a ridge, AG-RaNN budgets 1000–6000 | `afcm/agrann.csv` |
| 11 | Advection–reaction parameters | `run_experiment("example3_domain_split")` |
| 12 | Burgers, Cases 1–4 | `experiments/example3_burgers/` |
| 13 | Burgers growth, seed 1 | `burgers_seeds/seed01.csv` |
| 14 | Burgers growth, seeds 1–20 | `burgers_seeds/summary.csv` |
| 15 | Viscous Burgers, 16 width pairs and two initialization rules | `example3_burgers_case2/case2.csv` |
| 16 | Paired Gaussian scales and gradient, seeds 1–5 | `burgers_sensitivity/sensitivity.csv` |
| 17 | Shock, stopping rule and interface detection | `burgers_case4/growth.csv` and `shock.csv` |
| 18 | Burgers time breakdown including both layer fits | `timings/table_18.csv` |
| 19 | Allen–Cahn parameters | `run_experiment("example5_seed",1)` |

Table 5 needs iFEM on the MATLAB path, including `squaremesh`,
`setboundary`, `femPoisson` and `afemPoisson`. The driver records both
absolute and relative errors and flags the reported mesh sizes. The
comparison columns for AFCM in Table 10 come from Tables 2 and 4 of
Deng, He and Wang, reference [9] of the manuscript. The local computation
covers the AG-RaNN columns, with total width M = 500 + m2.
Case 6 uses incremental QR. Case 7 uses a dense rectangular solve.

```matlab
reproduce_table(4)              % all five paired seeds
reproduce_table(10,[6 7],1000)  % the smallest budget for both cases
reproduce_table(14)             % 100 errors, five stages per seed
reproduce_table(17)             % both second layers, Gaussian partition
test_paper_results('generated',[4 14 17])
```

The last command checks only generated records. A selected table requires
all its rows. See [validation](validation.md) for coverage and precision.
Avoid mixing partial sweeps with full sweeps in the same output directory.

## Figures

| Figure | Command or source |
|---|---|
| 1, 3, 4 | Run `RaNN_shortcut.m`, `RaNN_neurongrowth.m`, `RaNN_layergrowth.m` under `experiments/paper_figures/network_architecture/` |
| 2 | Static flow diagram under `figures/reference/figure/network_architecture/flow.png` |
| 5–7 | `reproduce_figure_05_07` includes the forcing and candidate spectra in Figure 6 |
| 8 | `reproduce_figure_08` |
| 9 | `reproduce_figure_09` draws the nonlocal and localized bases |
| 10 | `reproduce_figure_10` |
| 11 | `reproduce_figure_11` |
| 12–14 | `reproduce_figure_12_14` runs each configuration with seed 1 |
| 15 | `reproduce_figure_15` runs five polyharmonic orders and 20 seeds, validates and plots the 100 errors |
| 16 | `reproduce_figure_16` |
| 17–18 | `reproduce_figure_17_18` |
| 19–22 | `reproduce_figure_19_22` |
| 23–24 | `reproduce_figure_23_24` trains 100 models and plots both averages |

`run_all` runs the numerical figure drivers. Use the table commands for
additional scale, width and seed sweeps. The largest dense solves require
substantial memory. For Table 8 the largest design matrix alone occupies
about 16.7 GB before QR workspace. The published path uses dense QR.
`reproduce_table(8,'incremental')` uses less memory and may change
roundoff and numerical rank. Run expensive studies sequentially.

## Measurement details

- The 1-D Poisson transform samples 10001 points including both endpoints.
  The least-squares fit uses 2000 interior points. Example 2 uses a
  200-by-200 half-open Fourier grid and a 240-by-240 error quadrature.
- Tables 4 and 16 use the same first fit, centers and random matrix at
  every scale for a given seed. Poisson uses scales 5, 10 and 20. Burgers
  uses 3.5, 7 and 14. Its gradient rule scales the gradient by 0.1.
- Example 3 splits each of 512 horizontal sections at exact jumps and
  detected crossings. Each segment gets a 24-point Gauss rule. The first
  row of `advection_reaction/segmented.csv` uses the midpoint threshold.
- In Example 4 Case 4 the stopping test integrates the absolute difference
  of successive approximations and uses tolerance 0.05. The Gaussian fit
  supplies the range midpoint and both subnetwork assignments. The fitted
  shock line supplies 499 Rankine–Hugoniot constraints. The reported final
  error uses segmented quadrature at 4096 time nodes. The coarse diagnostic
  in the timing log uses a different quadrature.
- Tables 7 and 18 average three runs with seed 1. Timings depend on hardware
  and load. Both comparison fits are timed in Table 18.
- For Figure 15, interrupted sweeps resume from `results/polyharmonic/P*.mat`.
  For Example 5 use `run_experiment("example5_ensemble",100,true)` to resume
  saved seed runs from the same configuration. Figure 23 averages individual
  errors. Figure 24 averages the solutions pointwise and then measures error.
