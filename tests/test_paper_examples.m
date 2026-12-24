function test_paper_examples()
%TEST_PAPER_EXAMPLES Verify the archived independent quadratures and seed sets.
ref=fullfile(agrann.project_root(),'results','reference');
t=readtable(fullfile(ref,'example03.csv'));
assert(t.ny(1)==512 && t.nxPerInterval(1)==24);
assert(abs(t.threshold(1)-0.5041)<0.00005);
assert(abs(t.initRel(1)-0.222)<0.0005 && abs(t.refitRel(1)-0.169)<0.0005);
assert(abs(t.misArea(1)*100-1.48)<0.005);
s=readtable(fullfile(ref,'shock.csv'));
assert(s.nt==4096 && abs(s.relativeL2-0.0244)<0.00005);
p=readtable(fullfile(ref,'figure15.csv'));
assert(height(p)==100 && all(isfinite(p.relative_L2_error) & p.relative_L2_error>0));
settings=[1 1.5 41.5 28; 2 1 29.5 22; 4 1 21.5 21; 6 0.5 17.5 20; 8 1.5 15 24];
for k=1:size(settings,1)
    rows=p(p.P==settings(k,1),:);
    assert(isequal(sort(rows.seed),(1:20)'));
    assert(all([rows.r_x rows.r_y rows.N_FFT]==settings(k,2:4),'all'));
end
f=fullfile(ref,'allen_cahn_ensemble.mat');
data=load(f,'seed_errors');
assert(numel(data.seed_errors)==100);
[e,~,m]=run_experiment('example5_average',f,false);
assert(abs(e-6.14e-5)<5e-8 && abs(m-1.07e-4)<5e-7);
fprintf('Segmented quadratures, polyharmonic settings and both Allen-Cahn errors: PASS.\n');
end
