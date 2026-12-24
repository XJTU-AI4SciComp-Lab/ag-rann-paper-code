function reproduce_figure_15()
%REPRODUCE_FIGURE_15 Train the five polyharmonic models for each of 20 seeds.
run_experiment("example2_polyharmonic");
run_experiment("example2_validate");
run_experiment("example2_plot");
end
