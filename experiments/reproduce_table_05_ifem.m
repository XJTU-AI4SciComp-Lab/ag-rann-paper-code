function report = reproduce_table_05_ifem()
%REPRODUCE_TABLE_05_IFEM Compare uniform P1/P2/P3 and adaptive P1 in Table 5.
%   Add the external iFEM toolbox to the MATLAB path first. The original
%   scripts in example1_poisson/case2/iFEM are preserved for reference.
%   Call the solvers here to avoid clearing the caller's workspace, opening
%   figures, or refining beyond the levels needed for the comparison.
for name = ["squaremesh","setboundary","femPoisson","afemPoisson"]
    if exist(name,"file") ~= 2
        error("agrann:reproduce_table_05_ifem:MissingIFEM", ...
            "Add iFEM to the MATLAB path. Missing function: %s.",name);
    end
end

root = fileparts(fileparts(mfilename("fullpath")));
oldPath = path;
cleanup = onCleanup(@() path(oldPath)); %#ok<NASGU>
addpath(fullfile(root,"src"),fullfile(root,"experiments", ...
    "example1_poisson","case2","iFEM"),"-begin");
pde = A120data();
% Standard iFEM getL2error returns an absolute norm. Preserve it alongside
% the relative error using the manuscript's 100-by-100 quadrature for ||u||.
[xy,w] = agrann.gauss_legendre_2d(100,0,1,0,1);
exactNorm = sqrt(w' * pde.exactu(xy).^2);

methods = ["P1","P2","P3","adaptive P1"];
uniform = [1089 4225 16641 66049 263169];
dofs = {uniform, uniform, [625 2401 9409 37249 148225], ...
    [541 2169 9691 39641 155665]};
levels = [7 6 5 100];
traces = cell(4,1);
for k = 1:4
    adaptive = k == 4;
    h = 0.5;
    if adaptive, h = 0.25; end
    [node,elem] = squaremesh([0 1 0 1],h);
    mesh = struct('node',node,'elem',elem, ...
        'bdFlag',setboundary(node,elem,'Dirichlet'));
    % iFEM stops after the first solve with N > maxN.
    opt = struct('L0',1,'maxIt',levels(k),'maxN',dofs{k}(end)-1, ...
        'plotflag',0,'rateflag',0,'dispflag',0,'printlevel',0);
    if adaptive
        opt.theta = 0.4;
        err = afemPoisson(mesh,pde,opt);
    else
        opt.elemType = char(methods(k));
        [~,~,err] = femPoisson(mesh,pde,opt);
    end
    n = err.N(:);
    raw = err.L2(:);
    onGrid = ismember(n,dofs{k});
    if ~all(ismember(dofs{k},n))
        warning("agrann:reproduce_table_05_ifem:DifferentMesh", ...
            "%s did not reach every reported DoF. See all_levels.csv.",methods(k));
    end
    traces{k} = table(repmat(methods(k),numel(n),1),n,raw,raw/exactNorm,onGrid, ...
        'VariableNames',{'Method','DoF','AbsoluteL2','RelativeL2','InTable'});
end
levelsUsed = vertcat(traces{:});
report = levelsUsed(levelsUsed.InTable,1:4);
writetable(levelsUsed,agrann.result_file("ifem","all_levels.csv"));
writetable(report,agrann.result_file("ifem","table_05.csv"));
disp(report)
end
