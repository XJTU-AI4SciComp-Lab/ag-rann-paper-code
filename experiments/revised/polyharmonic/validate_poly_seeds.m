function validate_poly_seeds(out)
%VALIDATE_POLY_SEEDS Integrate the 100 saved error fields and check the CSVs.
%   By default, use results/polyharmonic. To verify another complete sweep,
%   pass the folder containing the MAT checkpoints and their CSV summaries.
if nargin < 1
    out = fullfile(agrann.project_root(),'results','polyharmonic');
end
T = readtable(fullfile(out,'seeds.csv'));
S = readtable(fullfile(out,'summary.csv'));
R = paper_frequencies();
q = load(fullfile(out,'quadrature.mat'));
assert(height(T)==100 && isequal(S.P, [1;2;4;6;8]) && isequal(R.P,S.P));
assert(isequal(size(q.xy),[240^2 2]) && all(q.w>0) && abs(sum(q.w)-4)<1e-10);
exact = sin(pi*q.xy(:,1)).*sin(20*pi*q.xy(:,2));
assert(isequal(exact,q.exact));
rootw = sqrt(q.w);
denom = norm(rootw.*exact);
for j = 1:height(S)
    p = S.P(j);
    a = load(fullfile(out,sprintf('P%d.mat',p)));
    rows = sortrows(T(T.P==p,:),'seed');
    assert(a.P==p && isequal(rows.seed,(1:20)') && S.count(j)==20);
    assert(isequal(size(a.errors),[240^2 20]) && all(isfinite(a.errors(:))));
    assert(all(rows.blocksize>0) && all(rows.seconds>0));
    assert(all(rows.r_x==R.r_x(j) & rows.r_y==R.r_y(j) & ...
               rows.N_FFT==R.candidate_fft_count(j)));
    assert(all(abs(rows{:,:}./a.data-1)<1e-12,'all'));
    v = vecnorm(rootw.*a.errors,2,1)'/denom;
    assert(all(v>0) && all(abs(v./rows.relative_L2_error-1)<1e-11));
    ensemble = norm(rootw.*mean(a.errors,2))/denom;
    stats = [p,20,v(1),mean(v),std(v),min(v),median(v),max(v), ...
             ensemble,mean(rows.seconds),max(v)/min(v)];
    assert(all(abs(stats./S{j,:}-1)<1e-10));
    fprintf('P=%d  20 runs  min=%.9g  max=%.9g\n',p,min(v),max(v));
end
fprintf('Verified all 100 errors and all five summaries.\n');
end
