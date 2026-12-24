# Adaptive-Growth Randomized Neural Networks (AG-RaNN)

Official MATLAB implementation for the paper *Adaptive-Growth Randomized
Neural Networks: Algorithms, Theory, and PDE Applications*.

The [reproduction guide](docs/reproduction.md) maps all 19 tables and 24
figures of the revised manuscript to the MATLAB drivers, reference data
and external comparisons. The new numerical Example 2 shifts the numbering
of advection–reaction, Burgers and Allen–Cahn to Examples 3, 4 and 5.

## Paper Information

- **Title:** Adaptive-Growth Randomized Neural Networks: Algorithms, Theory, and PDE Applications
- **Authors:** Haoning Dang, Fei Wang, Song Jiang
- **Earlier preprint:** arXiv:2408.17225v3
- **Corresponding author:** Fei Wang, `feiwang.xjtu@xjtu.edu.cn`
- **Code maintainer:** Haoning Dang, `haoningdang.xjtu@stu.xjtu.edu.cn`

## Method Summary

AG-RaNN constructs the hidden parameters without gradient-based training.
Linear residuals lead to a linear least-squares problem. The nonlinear PDE
examples solve a linear least-squares problem at each Picard or Newton step.
The four components are

1. frequency-based parameter initialization;
2. neuron growth;
3. layer growth with localized basis functions;
4. domain splitting for discontinuous or piecewise-smooth solutions.

The numerical experiments cover Poisson, polyharmonic, advection–reaction,
Burgers and Allen–Cahn equations.

For computational efficiency, the growth procedures for different examples are
implemented as experiment-specific MATLAB drivers instead of a single generic
growth solver. The shared package contains reusable numerical building blocks,
while each experiment keeps its optimized assembly, residual evaluation, and
growth logic.

## Repository Layout

```text
.
|-- README.md
|-- LICENSE
|-- CITATION.cff
|-- startup.m
|-- run_experiment.m
|-- src/+agrann/                 # shared MATLAB implementation
|-- examples/minimal_poisson_1d/ # quick deterministic example
|-- experiments/                 # paper experiments and reproduction scripts
|-- data/                        # required input data
|-- results/                     # generated and reference numerical results
|-- figures/                     # reference and generated figures
|-- tests/                       # MATLAB tests
`-- docs/                        # method and reproduction documentation
```

## Requirements

- MATLAB R2025b or a compatible release;
- Symbolic Math Toolbox;
- Statistics and Machine Learning Toolbox;
- Parallel Computing Toolbox and a CUDA-capable GPU are optional;
- the Table 5 finite-element comparison additionally requires iFEM.

The supplied experiments use CPU linear solves by default.

## Installation

Clone the repository, open MATLAB, and run:

```matlab
cd("path/to/ag-rann-paper-code")
startup
```

No additional setup is required for the core MATLAB experiments.

## Quick Start

```matlab
startup
run("examples/minimal_poisson_1d/run.m")
```

Verified output with MATLAB R2025b:

```text
minimal_poisson_1d relative_L2_error = 3.9489199889868488e-12
```

The result is saved to `results/minimal_poisson_1d/metrics.csv`.

## Reproduce Results

To compare archived results against the revised tables without a full sweep:

```matlab
startup
addpath('tests')
test_paper_results
```

To run individual computations and verify their outputs:

```matlab
startup
addpath('tests')
reproduce_table(4)
reproduce_table(17)
test_paper_results('generated',[4 17])
```

Use the [reproduction guide](docs/reproduction.md) for the complete
figure and table map, memory requirements and seed ranges. For example,
`run_experiment('example3_domain_split')` computes the segmented
advection–reaction errors and produces Figure 16. `run_all` runs
numerical Figures 5–24. The largest sweeps can take many hours.

## Tests

Run the self-contained MATLAB test suite:

```matlab
startup
addpath("tests")
run_tests
```

The suite tests the shared numerical routines, a deterministic PDE reference
run, and the minimal example. Validation details are available in
[docs/validation.md](docs/validation.md).

## Data

`data/allen_cahn/AC_cosine.mat` contains the Allen-Cahn reference solution.
The mean solution and per-seed errors are supplied in a compact archive.
Regenerate all 100 solutions with

```matlab
run_experiment("example5_ensemble", 100)
```

See [data/README.md](data/README.md) for details. The iFEM comparison drivers
retain their upstream copyright notices; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

If you use this code, please cite:

```bibtex
@article{dang2026agrann,
  title   = {Adaptive-Growth Randomized Neural Networks: Algorithms, Theory, and PDE Applications},
  author  = {Dang, Haoning and Wang, Fei and Jiang, Song},
  year    = {2026},
}
```

Machine-readable citation metadata is available in `CITATION.cff`.

## License

BSD 3-Clause License. See [LICENSE](LICENSE).
