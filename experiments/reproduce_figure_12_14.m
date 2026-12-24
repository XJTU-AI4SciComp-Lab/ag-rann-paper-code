function reproduce_figure_12_14()
%REPRODUCE_FIGURE_12_14 Use seed 1 in all three configurations of Table 9.
for config = ["ring4","ring16","grid8"]
    run_experiment("example1_case5",char(config),true,1);
end
end
