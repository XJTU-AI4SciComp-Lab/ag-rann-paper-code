function summary = AdvectionReaction_2net(makeFigure)
%ADVECTIONREACTION_2NET Example 3. Train once, then refit both subnetworks
% for each threshold, including the 0.5 comparison. Only the midpoint fit
% is plotted. Set makeFigure to false for a numerical run without plotting.
if nargin < 1, makeFigure = true; end
state = rng;
restoreRng = onCleanup(@()rng(state)); %#ok<NASGU>
warnings = warning;
restoreWarnings = onCleanup(@()warning(warnings)); %#ok<NASGU>
warning('off','MATLAB:rankDeficientMatrix');
exact = @agrann.problems.advection_reaction_step_solution;
rhs = @agrann.problems.advection_reaction_step_forcing;
rng(1)
m=1000;
atv1=@(x) exp(-x .^ 2 ./ 2);
diff1_atv1=@(x) -x .* exp(-x .^ 2 / 2);
W=[unifrnd(-20,20,1,m); unifrnd(-1,1,1,m)];
b=[unifrnd(0,1,1,m); unifrnd(0,1,1,m)];
b=-sum(b.*W,1);
s=linspace(1e-10,1-1e-10,100);
[xx,yy]=meshgrid(s,s);
pti=[xx(:),yy(:)];
ptb=[linspace(0,1,200)',zeros(200,1)];
Ai=W(2,:).*diff1_atv1(pti * W + b)+atv1(pti * W + b);
Ab=atv1(ptb * W + b);
coef0=agrann.solve_output_layer([Ai;Ab],[rhs(pti);exact(ptb)],0,1);
pi0=atv1(pti * W + b)*coef0;
pb0=atv1(ptb * W + b)*coef0;

thresholds = [(min(pi0)+max(pi0))/2; 0.5];
coefficients = zeros(2*m, numel(thresholds));
for k = 1:numel(thresholds)
    lowI = pi0 < thresholds(k);
    highI = ~lowI;
    lowB = pb0 < thresholds(k);
    highB = ~lowB;
    A = [blkdiag(Ai(lowI,:),Ai(highI,:)); blkdiag(Ab(lowB,:),Ab(highB,:))];
    F = [rhs(pti(lowI,:)); rhs(pti(highI,:)); exact(ptb(lowB,:)); exact(ptb(highB,:))];
    coefficients(:,k) = agrann.solve_output_layer(A,F);
end
clear A Ai Ab
summary = segmentedErrors(W,b,coef0,coefficients,thresholds);
disp(summary);
writetable(summary,agrann.result_file('advection_reaction','segmented.csv'));
if makeFigure
    grid = linspace(0,1,500);
    [X,Y] = meshgrid(grid);
    points = [X(:),Y(:)];
    values = evaluate(points(:,1),points(:,2),W,b,[coef0,reshape(coefficients(:,1),m,2)]);
    split = values(:,2);
    high = values(:,1) >= thresholds(1);
    split(high) = values(high,3);
    fig = figure('Units','centimeter','Position',[5 5 36 10],'Renderer','painters');
    subplot(1,3,1)
    Draw2D_single(X,Y,exact(points));
    subplot(1,3,2)
    Draw2D_single(X,Y,values(:,1));
    subplot(1,3,3)
    Draw2D_single(X,Y,split);
    print(fig,agrann.figure_file('ex2_case2_unknown.eps'),'-depsc2')
end
end

function summary = segmentedErrors(W,b,coef0,coefficients,thresholds)
% Locate all threshold crossings along each horizontal line. Integrating
% over the combined exact and predicted cuts resolves narrow error bands.
ny = 512;
nx = 24;
ns = 4000;
[y,wy] = rule(ny);
[qx,qw] = rule(nx);
xs = linspace(0,1,ns+1)';
zz = reshape(evaluate(repmat(xs,ny,1),repelem(y,ns+1),W,b,coef0),ns+1,ny);
rows = zeros(numel(thresholds),6);
for k = 1:numel(thresholds)
    t=thresholds(k); high=zz>=t;
    [is,iy]=find(diff(high,1,1));
    counts=accumarray(iy,1,[ny,1]);
    lo=xs(is); hi=xs(is+1); yy=y(iy);
    fpos=high(sub2ind(size(high),is,iy));
    for iter=1:14
        mid=.5*(lo+hi);
        val=evaluate(mid,yy,W,b,coef0);
        L=(val>=t)==fpos;
        lo(L)=mid(L); hi(~L)=mid(~L);
    end
    root=.5*(lo+hi);
    left=zeros(numel(root)+10*ny,1); right=left; ref=left; group=left; row=left;
    j=0; ii=0;
    for ip=1:ny
        cur=root(ii+1:ii+counts(ip)); ii=ii+counts(ip);
        cuts=sort([(0:10)'/10;cur]);
        c=.5*(cuts(1:end-1)+cuts(2:end)); idx=j+(1:numel(c));
        left(idx)=cuts(1:end-1); right(idx)=cuts(2:end); row(idx)=ip;
        ref(idx)=double(mod(floor(10*c),2)==0);
        group(idx)=mod(double(high(1,ip))+sum(c>cur',2),2);
        j=j+numel(c);
    end
    len=right-left;
    wi=wy(row).*len; den=sum(wi.*ref);
    assert(abs(den-0.5)<1e-10);
    missed = sum(wi(group~=ref));
    xx = reshape(qx*len'+left',[],1);
    yy = repelem(y(row),nx);
    w = reshape(qw*wi',[],1);
    high = repelem(logical(group),nx);
    truth = repelem(ref,nx);
    v = evaluate(xx,yy,W,b,[coef0, reshape(coefficients(:,k),[],2)]);
    split = v(:,2);
    split(high) = v(high,3);
    initRel = sqrt(w'*((v(:,1)-truth).^2)/den);
    refitRel = sqrt(sum(w.*(split-truth).^2)/den);
    rows(k,:) = [t,initRel,missed,refitRel,min(counts),max(counts)];
end
summary = array2table(rows,'VariableNames', ...
    {'threshold','initRel','misArea','refitRel','minRoots','maxRoots'});
end

function output = evaluate(x,y,W,b,coef)
% Evaluate in blocks to avoid forming the full scan-by-feature matrix.
output = zeros(numel(x),size(coef,2));
for j=1:4096:numel(x)
    i=j:min(j+4095,numel(x));
    output(i,:) = exp(-([x(i),y(i)]*W+b).^2./2)*coef;
end
end

function [x,w]=rule(n)
j=(1:n-1)'; d=j./sqrt(4*j.^2-1);
[V,D]=eig(diag(d,1)+diag(d,-1),'vector');
[x,p]=sort((D+1)/2); w=(V(1,p)').^2;
end
