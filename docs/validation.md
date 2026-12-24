# Numerical validation

Run the following commands in the project root with MATLAB.

```matlab
startup
addpath('tests')
run_tests
```

The fast tests exercise the shared routines, a small deterministic Poisson
fit and the minimal example. They also compare the archived numerical
records with the revised manuscript. This comparison does not train the
large models.

## Checking the paper tables

`test_paper_results` checks 192 numerical entries in Tables 2, 3, 4, 6,
8, 9, 10, 13, 14, 15, 16 and 17. The test reconstructs statistics from
the individual seeds with the sample standard deviation, verifies the
seed sets and checks the width and frequency sequences. Numerical tolerance
is half a unit of the last printed digit for each entry. Inputs and printed
expectations are separate. The training code never reads expected errors.

For fresh results choose the generated mode after running the matching
drivers. For example:

```matlab
reproduce_table(13)
reproduce_table(17)
test_paper_results('generated',[13 17])
```

This mode requires actual solver outputs. It fails on missing or
incomplete data. Table 13 also uses the first seed of a full Table 14 run.
The finite element comparison depends on external iFEM. The eight AFCM
comparison errors are published values from reference [9]. These entries
and elapsed times are outside the numerical test.

## Additional checks

- `run_experiment('example2_validate')` integrates the saved pointwise
  errors of all 100 polyharmonic runs and checks their selected frequency
  ranges and summary statistics after the full sweep.
- The two piecewise integration benchmarks have reference files
  `example03.csv` and `shock.csv`. Check the initial and split relative
  errors in Example 3 and the 4096-node error in Example 4 Case 4.
- The Allen–Cahn archive contains 100 individual errors and the mean
  solution. The relative error of this solution is about 6.14e-5.
  The arithmetic mean of the individual errors is about 1.07e-4.

The reference environment uses MATLAB R2025b Update 5 on Windows with
eight computational threads. Dense least-squares problems can be sensitive
to numerical rank, threading and linear algebra libraries. Check these
settings before comparing the last digits across environments. Reference
file sizes and SHA-256 digests are listed in [reference_artifacts.csv](reference_artifacts.csv).
