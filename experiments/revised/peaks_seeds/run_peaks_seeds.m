function [summary, perSeed] = run_peaks_seeds(seeds)
%RUN_PEAKS_SEEDS Table 9. Train each peak configuration with the same seeds.
%   By default use seeds 1:20. The sample SD includes Bessel's correction.
%   Figure generation is separate and uses seed 1.
if nargin < 1, seeds = 1:20; end
validateattributes(seeds, {'numeric'}, {'vector','positive','integer','nonempty','finite'});
assert(numel(unique(seeds)) == numel(seeds),'Each seed must be distinct.');
original = rng;
cleanup = onCleanup(@()rng(original));
problems = ["ring4"; "ring16"; "grid8"];
perSeed = table();
stats = zeros(numel(problems),7);
for j = 1:numel(problems)
    problem = problems(j);
    values = zeros(numel(seeds),2);
    for k = 1:numel(seeds)
        seed = seeds(k);
        fprintf('Example 1, Case 5: %s, seed %d\n',problem,seed);
        [errors,I,err,w] = run_experiment('example1_case5',char(problem),false,seed);
        assert(numel(unique(I)) == 3500 && numel(err) == 10000);
        assert(all(isfinite(errors)) && abs(sqrt(w'*err.^2)-errors(2)) < 1e-11);
        values(k,:) = errors;
        row = table(problem,seed,errors(1),errors(2), ...
            'VariableNames',{'problem','seed','initial','final'});
        perSeed = [perSeed; row]; %#ok<AGROW>
        writetable(perSeed,agrann.result_file('peaks_seeds','peaks.csv'));
    end
    initial = values(:,1);
    final = values(:,2);
    stats(j,:) = [mean(initial),std(initial),mean(final),std(final), ...
                  min(final),median(final),max(final)];
end
summary = [table(problems,'VariableNames',{'problem'}), ...
    array2table(stats,'VariableNames',{'initial_mean','initial_std','mean','std','min','median','max'})];
writetable(summary,agrann.result_file('peaks_seeds','summary.csv'));
disp(summary)
end
