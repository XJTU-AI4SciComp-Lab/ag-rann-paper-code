# Results

The [reproduction guide](../docs/reproduction.md) lists output folders.
New calculations write to these folders and leave `reference/` intact.

The archived CSV files contain individual measurements for the tables,
the high-order study and the two discontinuous problems. Table 13 uses
seed 1 of `table14.csv`. The original small MAT files contain the width
sweeps for Tables 3, 8 and 15. Table 3 includes the revised nonlocal fit
in column 5. The time file is a historical record.

`allen_cahn_ensemble.mat` stores the mean solution and the 100 seed
errors computed from the original solutions. The full solution matrix
can be regenerated with `run_experiment("example5_ensemble",100)`.
