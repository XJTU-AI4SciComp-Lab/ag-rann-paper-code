function report = summarize_timings(stageMeans)
%SUMMARIZE_TIMINGS Combine the unrounded stage means into Table 7 or 18.
%   Accept the table returned by readtable or a *_stage_means.csv path.
%   Both second-layer fits count toward the Burgers timing.
if ~istable(stageMeans)
    stageMeans = readtable(stageMeans,'TextType','string');
end
problem = unique(string(stageMeans.Problem));
assert(isscalar(problem) && ismember(problem,["poisson","burgers"]), ...
    'Pass stage means for exactly one experiment.');
stage = string(stageMeans.Stage);
labels = ["Frequency initialization"; "Neuron growth"; "Layer growth"];
groups = [stage=="initial", startsWith(stage,"width_"), startsWith(stage,"layer_")];
if problem=="burgers"
    labels(1) = "Initialization";
    labels(end+1,1) = "Domain splitting";
    groups(:,end+1) = stage=="split_RH";
end
assert(all(sum(groups,2)==1) && all(any(groups,1)) && numel(unique(stage))==height(stageMeans), ...
    'Expected exactly one mean per stage, including initialization, growth and any split.');
setup = stageMeans.Frequency_s + stageMeans.Neuron_s + stageMeans.Layer_s + ...
    stageMeans.Split_s + stageMeans.Other_s;
values = [setup, stageMeans.Assembly_s, stageMeans.LeastSquares_s, ...
    stageMeans.Total_s, stageMeans.LSCalls];
assert(all(isfinite(values),'all') && ...
    all(abs(sum(values(:,1:3),2)-values(:,4)) < 1e-8*max(1,values(:,4))), ...
    'Each stage must cover setup, assembly and least-squares solves.');
rows = double(groups.') * values;
rows(end+1,:) = sum(rows,1);
report = [table([labels; "Total"],'VariableNames',{'Stage'}), ...
    array2table(rows,'VariableNames',{'Setup_s','Assembly_s','LeastSquares_s','Total_s','Solves'})];
end
