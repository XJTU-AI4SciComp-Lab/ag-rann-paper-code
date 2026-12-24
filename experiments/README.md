# Experiments

Run `startup` at the project root and use `run_experiment` or
`reproduce_table`. The [reproduction guide](../docs/reproduction.md)
maps each revised table and figure to a command.

The original folder names remain stable for existing scripts. In the
revision the polyharmonic problem is Example 2. The advection–reaction,
Burgers and Allen–Cahn drivers are now Examples 3, 4 and 5. The
`revised` directory contains the polyharmonic problem, the two new
Poisson geometries, paired sweeps, multiple-seed studies and timings.
The dispatcher adds the chosen directory temporarily so local plotting
and assembly helpers from different experiments remain isolated.
