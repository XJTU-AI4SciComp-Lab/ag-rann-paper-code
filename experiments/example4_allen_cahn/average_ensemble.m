function [relative_l2_error,mean_solution,mean_error] = average_ensemble(file,makePlots)
%AVERAGE_ENSEMBLE Example 5. Compute each error and the error of the mean separately.
% Default input comes from generate_ensemble. A compact archive containing
% individual errors and a pointwise mean can also be passed for plotting.
if nargin < 1 || isempty(file)
    file = agrann.result_file('example4_allen_cahn','result.mat');
end
if nargin < 2, makePlots = true; end
reference = load(agrann.data_file('allen_cahn','AC_cosine.mat'));
truth = reference.uu(:);
ensemble = load(file);
if isfield(ensemble,'V')
    assert(size(ensemble.V,1)==numel(truth));
    mean_solution = mean(ensemble.V,2);
    errors = vecnorm(ensemble.V-truth,2,1)/norm(truth);
else
    mean_solution = ensemble.mean_solution(:);
    errors = ensemble.seed_errors(:)';
end
assert(all(isfinite(mean_solution)) && all(isfinite(errors)) && ~isempty(errors));
relative_l2_error = norm(mean_solution-truth)/norm(truth);
mean_error = mean(errors);
n = numel(errors);
fprintf('%d individual errors, mean %.12g; error of the mean solution %.12g\n', ...
    n,mean_error,relative_l2_error);
if ~makePlots, return; end
assert(n==100,'Figures 23-24 require all 100 seed runs.');
out = table((1:n)',errors','VariableNames',{'seed','relativeL2'});
writetable(out,agrann.result_file('example4_allen_cahn','errors.csv'));
f = figure('Units','centimeter','Position',[5 5 30 15]);
semilogy(1:n,errors,'bo-','LineWidth',1);
hold on
p = plot([0 n],[mean_error mean_error],'r--');
set(gca,'FontSize',10,'FontWeight','bold','LineWidth',1);
xlabel('random seed'); ylabel('relative L^{2} errors');
legend(p,'average','Location','northeast');
print(f,agrann.figure_file('ex4_average.eps'),'-depsc2');
[T,X] = meshgrid(reference.tt,reference.x);
values = {truth,mean_solution,abs(mean_solution-truth)};
titles = {'reference solution','numerical solution','absolute error'};
f = figure('Units','centimeter','Position',[5 5 45 10]);
for k=1:3
    subplot(1,3,k);
    Draw2D(T,X,values{k});
    set(gca,'FontSize',10,'FontWeight','bold','LineWidth',1);
    title(titles{k});
end
print(f,agrann.figure_file('ex4_solution.eps'),'-depsc2');
end
