function [summary, runs] = run_burgers(seeds, modes)
%RUN_BURGERS Example 4, Case 2. Paired sensitivity experiment (Table 16).
% The full run pairs five seeds with gradient, r=3.5, r=7 and r=14.
% Run run_burgers(1,3) to check only seed 1 at r=7.
if nargin<1, seeds=1:5; end
if nargin<2, modes=1:4; end
validateattributes(seeds,{'numeric'},{'vector','nonempty','integer','>=',1,'<=',5});
validateattributes(modes,{'numeric'},{'vector','nonempty','integer','>=',1,'<=',4});
seeds=unique(seeds(:).','stable');
modes=unique(modes(:).','stable');
names=["gradient","joint3p5","joint7","joint14"];
ranges=[NaN,3.5,7,14];
runs=table();
for seed=seeds
    % Reuse the first fit, indicators and uniform random matrix across scales.
    values=burgers_layer_fit(seed,2000,2000,ranges(modes),true);
    for j=1:numel(modes)
        k=modes(j);
        mode=names(k);
        row=table(seed,mode,ranges(k),values(j,1),values(j,2),values(j,3), ...
            'VariableNames',{'seed','mode','r','e_initial','e_final','cut'});
        runs=[runs;row]; %#ok<AGROW>
    end
end
summary=table();
for k=modes
    mode=names(k);
    e=runs.e_final(runs.mode==mode);
    row=table(mode,numel(e),median(e),min(e),max(e), ...
        'VariableNames',{'mode','n','e_median','e_min','e_max'});
    summary=[summary;row]; %#ok<AGROW>
end
disp(summary)
if isequal(sort(seeds),1:5) && isequal(sort(modes),1:4)
    writetable(runs,agrann.result_file('burgers_sensitivity','per_seed.csv'));
    writetable(summary,agrann.result_file('burgers_sensitivity','sensitivity.csv'));
end
end
