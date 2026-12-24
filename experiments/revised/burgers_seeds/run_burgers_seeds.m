function [summary,stages] = run_burgers_seeds(seeds,makeFigure)
%RUN_BURGERS_SEEDS Example 4 Case 1. Use 1:20 for Table 14 (default).
% With makeFigure=true and seed 1, the same solver also draws Figure 18.
if nargin < 1, seeds = 1:20; end
if nargin < 2, makeFigure = false; end
validateattributes(seeds,{'numeric'},{'nonempty','vector','integer','>=',1,'<=',20});
seeds = unique(seeds(:).','stable');
if makeFigure, assert(isequal(seeds,1),'The paper figure uses only seed 1.'); end
oldrng = rng;
restoreRng = onCleanup(@()rng(oldrng)); %#ok<NASGU>
oldwarnings = warning;
restoreWarnings = onCleanup(@()warning(oldwarnings)); %#ok<NASGU>
warning('off','MATLAB:rankDeficientMatrix');
warning('off','MATLAB:nearlySingularMatrix');
S = prepare_burgers();
runs = cell(numel(seeds),1);
for i = 1:numel(seeds)
    rows = solve_burgers(seeds(i),S,makeFigure);
    assert(all(isfinite(rows.relativeL2)),'Nonfinite errors for seed %d.',seeds(i));
    runs{i} = rows;
    fprintf('rng(%d) errors:',seeds(i));
    fprintf(' %.9e',rows.relativeL2);
    fprintf('\n');
end
stages = vertcat(runs{:});
width = runs{1}.width;
count = repmat(numel(seeds),size(width));
errors = reshape(stages.relativeL2,numel(width),[]);
summary = table(width,count,mean(errors,2),std(errors,0,2),min(errors,[],2), ...
    median(errors,2),max(errors,[],2), ...
    'VariableNames',{'width','count','mean','std','min','median','max'});
% Never replace a completed twenty-seed output with a one-seed plot run.
if isequal(sort(seeds),1:20)
    writetable(stages,agrann.result_file('burgers_seeds','stages.csv'));
    writetable(summary,agrann.result_file('burgers_seeds','summary.csv'));
end
if any(seeds==1)
    writetable(stages(stages.seed==1,:),agrann.result_file('burgers_seeds','seed01.csv'));
end
end

function S = prepare_burgers()
% The quadrature, Cole-Hopf reference and candidate table are seed independent.
fprintf('Computing the 100-by-100 Cole-Hopf reference and candidate spectra.\n');
S.E = 0.1/pi;
S.g = @(x) exp(-x .^ 2 ./ 2);
S.dg = @(x) -x .* exp(-x .^ 2 / 2);
S.d2g = @(x) x .^ 2 .* exp(-x .^ 2 / 2) - exp(-x .^ 2 / 2);
syms x y
init = -sin(pi*x);
S.G = matlabFunction(int(init,x,0,y));
u0 = matlabFunction(init);
S.u0 = u0;
[S.err_pt,S.err_wt] = agrann.gauss_legendre_2d(100,0,1,-1,1);
S.U_err = reference(S.err_pt,S);
assert(all(isfinite(S.U_err)) && abs(sum(S.err_wt)-2)<1e-10);
eps0 = 1e-10;
[t,xg] = meshgrid(linspace(eps0,1-eps0,100),linspace(-1+eps0,1-eps0,200));
S.pti = [t(:),xg(:)];
tb = linspace(0,1,150)';
ic = [zeros(300,1),linspace(-1,1,300)'];
S.ptb = [tb,-ones(150,1);tb,ones(150,1);ic];
S.Fb = [zeros(300,1);u0(ic(:,2))];
[tx,ty] = ndgrid(0:1/100:1,-1:1/100:1);
S.tf = [tx(:),ty(:)];
S.sz = size(tx);
[w1,w2] = meshgrid(1:100);
S.Wf = [w1(:)';w2(:)'];
centered = S.tf - [0.5,0];
S.peaks = zeros(2,size(S.Wf,2));
% Chunk the independent FFTs so the 20,301 x 10,000 array need not be held.
for first = 1:100:size(S.Wf,2)
    ids = first:min(first+99,size(S.Wf,2));
    wf = S.Wf(:,ids);
    z = centered*wf;
    D2X = wf(1,:) .* S.dg(z) + wf(2,:) .* S.dg(z) .* S.g(z) ...
        - S.E * wf(2,:).^2 .* S.d2g(z);
    P = abs(fft2(reshape(D2X,[S.sz,numel(ids)])));
    P = P(1:51,1:101,:);
    [~,idx] = max(reshape(P,51*101,[]),[],1);
    S.peaks(:,ids) = peak_coordinates(idx);
end
end

function ij = peak_coordinates(indices)
% Use the original experiment's index conversion for both the
% candidate spectra and the residual. The input is a one-based linear index.
ij = [indices-floor(indices/51)*51;floor(indices/101)+1];
end

function U = reference(pts,S)
% Cole-Hopf representation for t>0. At t=0 use the initial profile.
G = S.G;
viscosity = S.E;
U = S.u0(pts(:,2));
for n = find(pts(:,1)>0)'
    t0 = pts(n,1);
    x0 = pts(n,2);
    H = @(y) G(y) + (x0-y).^2 / 2 ./ t0;
    U(n) = integral(@(y)(x0-y)./t0 .* exp(-H(y)/2/viscosity),-inf,inf) / ...
        integral(@(y)exp(-H(y)/2/viscosity),-inf,inf);
end
end

function stages = solve_burgers(seed,S,makeFigure)
r = [1;1];
eta = 200;
add = 200*ones(1,5);
steps = [10 5 5 5 5];
n = numel(add);

rows = zeros(n,9);
Ur = zeros(0,1);
W = zeros(2,0);
b = zeros(1,0);
Ab = zeros(size(S.ptb,1),0);
if makeFigure
    tx = reshape(S.tf(:,1),S.sz);
    ty = reshape(S.tf(:,2),S.sz);
    [Fx,Fy] = ndgrid(100*(0:50)/101,100*(0:100)/201);
    X_real = reference(S.tf,S);
    X_real = reshape(X_real,S.sz);
    fig = figure('Units', 'centimeter', 'Position', [5 5 33 12]);
    set(fig, 'renderer', 'painters')
    annotation('textbox',[.02 .66 .2 .2],'String',{'   Time Domain', 'numerical solution'},'EdgeColor','none')
    annotation('textbox',[.03 .365 .2 .2],'String',{'Time Domain', 'absolute error'},'EdgeColor','none')
    annotation('textbox',[.02 .07 .2 .2],'String',{'Frequency Domain', '        residual'},'EdgeColor','none')

end
rng(seed);
for k = 1:n
    start = tic;
    if k > 1
        [~,idx] = max(abs(P),[],'all');
        target = peak_coordinates(idx);
        ids = [find(S.peaks(1,:)>target(1) & S.peaks(2,:)>target(2)),size(S.Wf,2)];
        [~,id] = min(sum(S.peaks(:,ids).^2,1));
        r = S.Wf(:,ids(id));
    end
    m = add(k);
    Wnew = [unifrnd(-r(1),r(1),1,m);unifrnd(-r(2),r(2),1,m)];
    if k==1
        points = [unifrnd(0,1,1,m);unifrnd(-1,1,1,m)];
    else
        % Match the archived growth loop's single 2-by-m draw for b_add.
        points = unifrnd(0,1,2,m);
    end
    bnew = -sum(points.*Wnew,1);
    W = [W,Wnew]; %#ok<AGROW>
    b = [b,bnew]; %#ok<AGROW>
    Ur = [Ur;zeros(m,1)]; %#ok<AGROW>
    Ab = [Ab,S.g(S.ptb*Wnew+bnew)]; %#ok<AGROW>
    Ur = picard(S,W,b,Ab,eta,Ur,steps(k));
    U = S.g(S.err_pt*W+b)*Ur;
    err = sqrt(S.err_wt'*((U-S.U_err).^2))/sqrt(S.err_wt'*(S.U_err.^2));
    if k < n || makeFigure, P = residual_spectrum(S,W,b,Ur); end
    rows(k,:) = [seed,k,size(W,2),r(1),r(2),eta,steps(k),err,toc(start)];
    if makeFigure
        plotStateAfterSampling = rng;
        X = reshape(S.g(S.tf*W+b)*Ur,S.sz);
        plotStage(tx,ty,Fx,Fy,k,n,X,X_real,P);
        rng(plotStateAfterSampling);
    end
end
if makeFigure
    print(fig,agrann.figure_file('ex3_case1_Growing.eps'),'-depsc2');
end
stages = array2table(rows,'VariableNames', ...
    {'seed','stage','width','rt','rx','eta','picard','relativeL2','seconds'});
end

function Ur = picard(S,W,b,Ab,eta,Ur,steps)
z = S.pti*W+b;
V = S.g(z);
d = S.dg(z);
Vt = W(1,:).*d;
Vx = W(2,:).*d;
Vxx = W(2,:).^2 .* S.d2g(z);
clear z d
F = [zeros(size(S.pti,1),1);eta*S.Fb];
for it = 1:steps
    Ai = Vt + V*Ur .* Vx - S.E*Vxx;
    Ur = agrann.solve_output_layer([Ai;eta*Ab],F);
end
end

function P = residual_spectrum(S,W,b,Ur)
z = S.tf*W+b;
d = S.dg(z);
q = W(1,:) .* d * Ur + (W(2,:) .* d * Ur) .* (S.g(z)*Ur) ...
    - S.E * W(2,:).^2 .* S.d2g(z) * Ur;
P = abs(fft2(reshape(q,S.sz)));
P = P(1:51,1:101);
end

function plotStage(tx,ty,Fx,Fy,k,n,X,X_real,P)
    subplot(3, n, k)
    surf(tx, ty, X, EdgeColor = "none")
    set(gca,'FontSize',10,'FontWeight','bold','linewidth',1)
    view(2); colorbar
    axis square

    subplot(3, n, n + k)
    surf(tx, ty, abs(X - X_real), EdgeColor = "none")
    set(gca,'FontSize',10,'FontWeight','bold','linewidth',1)
    view(2); colorbar
    axis square

    subplot(3, n, 2 * n + k)
    surf(Fx(:, :), Fy(:, :), P, EdgeColor = "none")
    set(gca,'FontSize',10,'FontWeight','bold','linewidth',1)
    view(2); colorbar
    axis square
    axis([0 30 0 30])

end
