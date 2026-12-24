function res = Burgers1D_Growing_plot(makeFigure)
%BURGERS1D_GROWING_PLOT Figure 18 and Table 13 use seed 1 of Table 14.
if nargin < 1, makeFigure = true; end
root = agrann.project_root();
directory = fullfile(root,'experiments','revised','burgers_seeds');
oldpath = path;
restore = onCleanup(@()path(oldpath)); %#ok<NASGU>
addpath(directory,'-begin');
[~,stages] = run_burgers_seeds(1,makeFigure);
res = [stages.rt,stages.rx,stages.relativeL2]';
disp(res)
end
