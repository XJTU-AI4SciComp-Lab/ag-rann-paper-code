function reproduce_figure_23_24()
%REPRODUCE_FIGURE_23_24 Reproduce the Allen-Cahn ensemble results.

run_experiment("example5_ensemble", 100);
run_experiment("example5_average");
end
