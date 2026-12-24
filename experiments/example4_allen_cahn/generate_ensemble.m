function [z,V] = generate_ensemble(num_seeds,resume)
%GENERATE_ENSEMBLE Example 5. Resume interrupted runs with the second argument.
if nargin < 1, num_seeds = 100; end
if nargin < 2, resume = false; end
validateattributes(num_seeds,{'numeric'},{'integer','scalar','positive','<=',100});
z = zeros(20,num_seeds);
V = zeros(512*201,num_seeds);
for seed = 1:num_seeds
    file = agrann.result_file('example4_allen_cahn',sprintf('seed%03d.mat',seed));
    if resume && isfile(file)
        one = load(file,'errors','solution');
        errors = one.errors;
        solution = one.solution;
    else
        [errors,solution] = AllenCahn(seed);
        save(file,'errors','solution');
    end
    z(:,seed) = errors(:);
    V(:,seed) = solution(:);
    assert(all(isfinite(V(:,seed))) && all(isfinite(z(:,seed))));
    fprintf('Seed %d/%d: %.12g\n',seed,num_seeds,z(end,seed));
end
save(agrann.result_file('example4_allen_cahn','result.mat'),'z','V');
end
