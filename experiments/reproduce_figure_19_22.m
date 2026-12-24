function reproduce_figure_19_22()
%REPRODUCE_FIGURE_19_22 Reproduce Burgers Cases 2-4.

run_experiment("example4_case2");
run_experiment("example4_case3");
run_experiment("example4_case4_known");
run_experiment("example4_case4_all");
end
