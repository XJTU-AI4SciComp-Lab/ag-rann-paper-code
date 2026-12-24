function [summary,growth] = Burgers1D_case4_ALL(makeFigure)
%BURGERS1D_CASE4_ALL Example 4, Case 4, adaptive run (Table 17, Figure 22).
% The two layer-growth fits share the same shallow solution and random draws.
% Only the Gaussian fit defines the partition and the threshold crossings.
if nargin < 1, makeFigure = true; end
state = rng;
restoreRng = onCleanup(@()rng(state)); %#ok<NASGU>
oldwarn = warning;
restoreWarnings = onCleanup(@()warning(oldwarn)); %#ok<NASGU>
warning('off','MATLAB:rankDeficientMatrix');
warning('off','MATLAB:nearlySingularMatrix');
rng(1);

ni = 300;
nb = 400;
m = 100 * ones(1,4);
stopTolerance = 0.05;
m_add = 700;
r = 100;
r_init = [1,1];
eta0 = 20;
pw = 100;
grad_random = 10;
Fs = 100;
solu = @agrann.problems.burgers_step_solution;
left = 0;
right = 1;
bottom = -1;
top = 2;
res = zeros(3,length(m));
l1 = nan(size(m));

atv1 = @(x) exp(-x .^ 2 ./ 2);
diff1_atv1 = @(x) - x .* exp(- x .^ 2 / 2);

[atv0, diff1_atv0, ~] = agrann.wavelet_basis(0);
[atv21, diff1_atv21, ~] = agrann.wavelet_basis(0);

% The numerical comparison uses the symmetric sign convention at the jump.
atv22 = @(x) (sign(x) + 1) / 2 .* x + (sign(x) + 1) / 2;
diff1_atv22 = @(x) (sign(x) + 1) / 2;
err_n = 100;
[err_pt, err_wt] = agrann.gauss_legendre_2d(err_n, left, right, bottom, top);

U_err = solu(err_pt);

eps = 1e-10;
ptt1 = linspace(left + eps, right - eps, (right - left) / (top - bottom) * ni);
ptt2 = linspace(bottom + eps, top - eps, ni);
[pttx, ptty] = meshgrid(ptt1, ptt2);
pti = [pttx(:) ptty(:)];
ptt1 = linspace(left, right, (right - left) / (top - bottom) * nb)';
ptbb = [ptt1 bottom*ones(size(ptt1))];
ptbi = [zeros(nb, 1) linspace(bottom, top, nb)'];
ptb = [ptbb; ptbi];

T = 1 / Fs;
[tx, ty] = ndgrid(left : T : right, bottom : T : top);
L1 = length(left : T : right);
L2 = length(bottom : T : top);

Wf = linspace(0, r, pw + 1);
Wf = Wf(2 : end);
[Wf1, Wf2] = meshgrid(Wf);
Wf = [Wf1(:)'; Wf2(:)'];

% Compute the candidate FFTs in batches. Keep the frequency indexing and
% candidate order used in the reported MATLAB run.
maxPwt = zeros(2,pw^2);
frequencies = [tx(:)-(left+right)/2, ty(:)-(bottom+top)/2];
for ib = 1:200:pw^2
    idx = ib:min(ib+199,pw^2);
    w = Wf(:,idx);
    z = frequencies*w;
    D2X = w(1,:).*diff1_atv1(z) + w(2,:).*diff1_atv1(z).*atv1(z);
    spectrum = abs(fft2(reshape(D2X,L1,L2,numel(idx))));
    spectrum = spectrum(1:(L1+1)/2,1:(L2+1)/2,:);
    [~,peak] = max(spectrum,[],[1,2],'linear');
    peak = reshape(peak,1,[]) - (0:numel(idx)-1)*((L1+1)/2)*((L2+1)/2);
    maxPwt(:,idx) = [peak-floor(peak/((L1+1)/2))*((L1+1)/2); ...
        floor(peak/((L2+1)/2))+1];
end
clear D2X spectrum z

% Ten initial Picard steps, then five per added group of 100 neurons.
r = r_init;

W = [unifrnd(-r(1), r(1), 1, m(1)); unifrnd(-r(2), r(2), 1, m(1))];
b = [unifrnd(left, right, 1, m(1)); unifrnd(bottom, top, 1, m(1))];
b = - sum(b .* W, 1);

V_err1 = atv1(err_pt * W + b);

Ab = [atv1(ptbb * W + b); atv1(ptbi * W + b)];
Fb = solu(ptb);

Ur = zeros(m(1), 1);

V_atv1 = atv1(pti * W + b);
V_diff1_atv1 = diff1_atv1(pti * W + b);
V_diff1_atv1_1 = W(1, :) .* V_diff1_atv1;
V_diff1_atv1_2 = W(2, :) .* V_diff1_atv1;

for j = 1 : 10
    Ai = V_diff1_atv1_1 + V_atv1 * Ur .* V_diff1_atv1_2;

    A = [Ai; eta0 * Ab];
    F = [zeros(size(pti, 1), 1); eta0 * Fb];

    Ur = agrann.solve_output_layer(A, F);
end
err_L2_rel = sqrt(err_wt'*((V_err1*Ur-U_err).^2))/sqrt(err_wt'*(U_err.^2));
res(1:2, 1) = r;
res(3, 1) = err_L2_rel;

OLD = atv1(err_pt * W + b) * Ur;

X_lhs = reshape(W(1, :) .* diff1_atv1([tx(:) ty(:)] * W + b) * Ur + (W(2, :) .* diff1_atv1([tx(:) ty(:)] * W + b) * Ur) .* (atv1([tx(:) ty(:)] * W + b) * Ur), L1, L2);
Y_lhs = fft2(X_lhs);
P_lhs = abs(Y_lhs);
P_lhs = P_lhs(1 : (L1 + 1) / 2, 1 : (L2 + 1) / 2);

for i = 2 : length(m)
    [~, maxrhs] = max(abs(P_lhs), [], "all");
    maxrhs = [maxrhs - floor(maxrhs / ((L1 + 1) / 2)) * ((L1 + 1) / 2); floor(maxrhs / ((L2 + 1) / 2)) + 1];
    I = [find(maxPwt(1, :) > maxrhs(1) & maxPwt(2, :) > maxrhs(2)) pw ^ 2];
    [~, r] = min(sum(maxPwt(:, I) .^ 2, 1));
    r = Wf(:, I(r));
    fprintf('r = (%.6f, %.6f)\n', r(1), r(2))

    Ur = [Ur; zeros(m(i), 1)];

    W_add = [unifrnd(-r(1), r(1), 1, m(i)); unifrnd(-r(2), r(2), 1, m(i))];
    b_add = unifrnd(left, right, 2, m(i));
    b_add = - sum(b_add .* W_add, 1);
    W = [W, W_add];
    b = [b, b_add];

    Ab = [Ab, atv1(ptb * W_add + b_add)];

    V_atv1 = atv1(pti * W + b);
    V_diff1_atv1 = diff1_atv1(pti * W + b);
    V_diff1_atv1_1 = W(1, :) .* V_diff1_atv1;
    V_diff1_atv1_2 = W(2, :) .* V_diff1_atv1;

    for j = 1 : 5
        Ai = V_diff1_atv1_1 + V_atv1 * Ur .* V_diff1_atv1_2;

        A = [Ai; eta0 * Ab];
        F = [zeros(size(pti, 1), 1); eta0 * Fb];

        Ur = agrann.solve_output_layer(A, F);
    end
    current = atv1(err_pt * W + b) * Ur;
    err_L2_rel = sqrt(err_wt'*((current-U_err).^2))/sqrt(err_wt'*(U_err.^2));
    res(1:2, i) = r;
    res(3, i) = err_L2_rel;

    X_lhs = reshape(W(1, :) .* diff1_atv1([tx(:) ty(:)] * W + b) * Ur + (W(2, :) .* diff1_atv1([tx(:) ty(:)] * W + b) * Ur) .* (atv1([tx(:) ty(:)] * W + b) * Ur), L1, L2);
    Y_lhs = fft2(X_lhs);
    P_lhs = abs(Y_lhs);
    P_lhs = P_lhs(1 : (L1 + 1) / 2, 1 : (L2 + 1) / 2);

    % Approximate the space-time L1 difference in (5.20).
    changeL1 = err_wt' * abs(current - OLD);
    l1(i) = changeL1;
    fprintf('Width %d: L1 change = %.15g\n', numel(Ur), changeL1);
    if changeL1 < stopTolerance
        break
    end
    OLD = current;
end

growth = table(cumsum(m(1:i))',res(1,1:i)',res(2,1:i)',res(3,1:i)',l1(1:i)', ...
    'VariableNames',{'width','r1','r2','relativeL2','changeL1'});
disp(growth)
writetable(growth,agrann.result_file('burgers_case4','growth.csv'));
[X, Y] = meshgrid(linspace(left, right, 501), linspace(bottom, top, 501));

if makeFigure
    fig = figure('Position',[0 0 1500 1200]);
    values = atv1([X(:),Y(:)]*W+b)*Ur;
    plotRow(X,Y,values,solu,1)
end

% Use gradient magnitude to select the centers. Reuse columns whose
% coefficients vanish before appending any additional columns.
m = sum(m(1:i));

I2 = find(Ur == 0);
m2 = size(I2, 1);
if m2 < m_add
    I2 = [I2; (m + 1 : m + m_add - m2)'];
    m = m + m_add - m2;
    m2 = m_add;
end

I1 = (1 : m)';
I1(ismember(I1, I2)) = [];

[~, I] = sort((W(1, :) .* diff1_atv1(pti * W + b) * Ur) .^ 2 + (W(2, :) .* diff1_atv1(pti * W + b) * Ur) .^ 2);
I = I(end - m2 + 1:end);

grad = unifrnd(-grad_random,grad_random,2,m2);
G = sqrt(sum(grad .^ 2, 1));
V = (atv1(pti(I, :) * W + b) * Ur)';
V_diff1_atv1_0 = diff1_atv1(pti * W + b);
V_diff1_atv1_1 = W(1, :) .* V_diff1_atv1_0;
V_diff1_atv1_2 = W(2, :) .* V_diff1_atv1_0;

V_atv0_1 = atv0(grad(1, :) .* (pti(:, 1) - pti(I, 1)'));
V_atv0_2 = atv0(grad(2, :) .* (pti(:, 2) - pti(I, 2)'));
V_diff1_atv0_1 = grad(1, :) .* diff1_atv0(grad(1, :) .* (pti(:, 1) - pti(I, 1)'));
V_diff1_atv0_2 = grad(2, :) .* diff1_atv0(grad(2, :) .* (pti(:, 2) - pti(I, 2)'));

V_atv2_0 = V_atv1 * Ur * G - V .* G;
V_err0_1 = atv0(grad(1, :) .* (err_pt(:, 1) - pti(I, 1)'));
V_err0_2 = atv0(grad(2, :) .* (err_pt(:, 2) - pti(I, 2)'));
V_err1 = atv1(err_pt * W + b);

% Two five-step Newton solves from the same initial coefficients.
for fit = 1:2
    if fit == 1
        rho = atv21;
        drho = diff1_atv21;
    else
        rho = atv22;
        drho = diff1_atv22;
    end
    Ab(:, I2) = atv0(grad(1, :) .* (ptb(:, 1) - pti(I, 1)')) .* atv0(grad(2, :) .* (ptb(:, 2) - pti(I, 2)')) .* rho(atv1(ptb * W + b) * Ur * G - V .* G);

    Ur_new = [Ur; zeros(m - numel(Ur), 1)];
    V_atv2 = rho(V_atv2_0);
    V_diff1_atv2_0 = drho(V_atv2_0) .* G;
    V_diff1_atv2_1 = V_diff1_atv2_0 .* (V_diff1_atv1_1 * Ur);
    V_diff1_atv2_2 = V_diff1_atv2_0 .* (V_diff1_atv1_2 * Ur);
    V_err2 = rho(V_err1 * Ur * G - V .* G);
    for i = 1 : 5
        Un = V_atv1(:, I1) * Ur_new(I1) + V_atv0_1 .* V_atv0_2 .* V_atv2 * Ur_new(I2);
        Unx = V_diff1_atv1_2(:, I1) * Ur_new(I1) + V_atv0_1 .* (V_diff1_atv0_2) .* V_atv2 * Ur_new(I2) + ...
                                                   V_atv0_1 .* V_atv0_2 .* V_diff1_atv2_2 * Ur_new(I2);
        Ai(:, I1) = V_diff1_atv1_1(:, I1) + Un .* V_diff1_atv1_2(:, I1) + V_atv1(:, I1) .* Unx;

        Ai(:, I2) = V_diff1_atv0_1 .* V_atv0_2 .* V_atv2 + V_atv0_1 .* V_atv0_2 .* V_diff1_atv2_1 + ...
              Un .* (V_atv0_1 .* (V_diff1_atv0_2) .* V_atv2 + V_atv0_1 .* V_atv0_2 .* V_diff1_atv2_2) + ...
              V_atv0_1 .* V_atv0_2 .* V_atv2 .* Unx;

        Fi = Un .* Unx;

        A = [Ai; eta0 * Ab];
        F = [Fi; eta0 * Fb];

        Ur_new = agrann.solve_output_layer(A, F);

        err_point = V_err1(:, I1) * Ur_new(I1) + V_err0_1 .* V_err0_2 .* V_err2 * Ur_new(I2) - U_err;
    end

    layerRel = sqrt(err_wt'*(err_point.^2)/(err_wt'*(U_err.^2)));
    if fit == 1
        gaussianRel = layerRel;
        U_gaussian_quad = V_err1(:,I1)*Ur_new(I1) + V_err0_1.*V_err0_2.*V_err2*Ur_new(I2);
        mid = (min(U_gaussian_quad)+max(U_gaussian_quad))/2;
        gauss = struct('W',W,'b',b,'Ur',Ur,'grad',grad,'V',V,'G',G, ...
            'C',pti(I,:),'I1',I1,'I2',I2,'a',Ur_new,'mid',mid);
    else
        discontinuousRel = layerRel;
        if makeFigure
            discontinuous = gauss;
            discontinuous.a = Ur_new;
        end
    end
end
clear A Ai V_atv0_1 V_atv0_2 V_diff1_atv0_1 V_diff1_atv0_2 V_atv2 V_atv2_0 V_diff1_atv2_0 V_diff1_atv2_1 V_diff1_atv2_2 V_atv1 V_diff1_atv1_1 V_diff1_atv1_2 V_diff1_atv1_0;

% Evaluate the Gaussian model on the interior, boundary and 501 x 501
% detection grid. The fitted line is used only for the jump constraints.
Ii2 = eval_gate(gauss,pti) > mid;
Ii1 = ~Ii2;
Ib2 = eval_gate(gauss,ptb) > mid;
Ib1 = ~Ib2;
gridPoints = [X(:),Y(:)];
% Match the detection-grid batch size used in the archived sensor fit.
% The fitted speed enters a rank-deficient solve and can amplify roundoff.
U_split_grid = zeros(size(X));
for ib = 1:8192:numel(X)
    idx = (ib:min(ib+8191,numel(X)))';
    U_split_grid(idx) = eval_gate(gauss,[X(idx),Y(idx)]);
end
if makeFigure
    plotRow(X,Y,U_split_grid(:),solu,2)
    plotRow(X,Y,gate(discontinuous,gridPoints,atv22),solu,3)
end
m = 500;
Ur = zeros(2 * m, 1);

r = 2;
W = unifrnd(-r, r, 2, m);
b = [unifrnd(left, right, 1, m); unifrnd(bottom, top, 1, m)];
b = - sum(b .* W, 1);

t_detect = X(1, :)';
x_detect = nan(size(t_detect));

for k = 1 : length(t_detect)
    q = U_split_grid(:, k) - mid;
    j = find(q(1:end-1) .* q(2:end) <= 0, 1, 'first');

    if ~isempty(j)
        y1 = Y(j, k);
        y2 = Y(j + 1, k);
        q1 = q(j);
        q2 = q(j + 1);

        if abs(q2 - q1) > 1e-12
            x_detect(k) = y1 - q1 * (y2 - y1) / (q2 - q1);
        else
            x_detect(k) = 0.5 * (y1 + y2);
        end
    end
end

valid = isfinite(x_detect) & t_detect > left + eps & t_detect < right - eps;
t_RH = t_detect(valid);
x_detect = x_detect(valid);

assert(numel(t_RH)==size(X,2)-2,'Expected a crossing at every interior time.');
s_est = (t_RH' * x_detect) / (t_RH' * t_RH);
fprintf('Detected shock speed = %.15g, interface points = %d\n', s_est, numel(t_RH));
x_RH = s_est * t_RH;
pt_RH = [t_RH, x_RH];

% The linear Rankine-Hugoniot constraint is u_low+u_high=2*s_est.
eta_RH = eta0;
B_RH = atv1(pt_RH * W + b);
A_RH = [B_RH, B_RH];
F_RH = 2 * s_est * ones(length(t_RH), 1);

V_atv1 = atv1(pti * W + b);
V_diff1_atv1 = diff1_atv1(pti * W + b);
V_diff1_atv1_1 = W(1, :) .* V_diff1_atv1;
V_diff1_atv1_2 = W(2, :) .* V_diff1_atv1;
V_atv1 = blkdiag(V_atv1(Ii1, :), V_atv1(Ii2, :));
V_diff1_atv1_1 = blkdiag(V_diff1_atv1_1(Ii1, :), V_diff1_atv1_1(Ii2, :));
V_diff1_atv1_2 = blkdiag(V_diff1_atv1_2(Ii1, :), V_diff1_atv1_2(Ii2, :));

Ab = atv1(ptb * W + b);
Ab = blkdiag(Ab(Ib1, :), Ab(Ib2, :));
Fb = [solu(ptb(Ib1, :)); solu(ptb(Ib2, :))];

for i = 1 : 2
    Ai = V_diff1_atv1_1 + V_atv1 * Ur .* V_diff1_atv1_2;

    A = [Ai; eta0 * Ab; eta_RH * A_RH];
    F = [zeros(size(Ai, 1), 1); eta0 * Fb; eta_RH * F_RH];

    Ur = agrann.solve_output_layer(A, F);
end
model = struct('W',W,'b',b,'a',reshape(Ur,m,2),'gauss',gauss);
relativeL2 = segmentedError(model);
threshold = mid;
shockSpeed = s_est;
interfacePoints = numel(t_RH);
summary = table(relativeL2,threshold,shockSpeed,gaussianRel,discontinuousRel,interfacePoints);
disp(summary)
writetable(summary,agrann.result_file('burgers_case4','shock.csv'));
if makeFigure
    values = split_values(model,gridPoints,U_split_grid(:)>mid);
    plotRow(X,Y,values,solu,4)
    print(fig,agrann.figure_file('ex3_case4_all.eps'),'-depsc')
end
end

function plotRow(X,Y,values,solu,row)
offset = (row-1)*4;
subplot(4,4,offset+1)
Draw2D(X,Y,values);
subplot(4,4,offset+2)
Draw2D_3(X,Y,values);
subplot(4,4,offset+3)
Draw1D_1(X,Y,values,solu);
subplot(4,4,offset+4)
Draw1D_2(X,Y,values,solu);
end

function relativeL2 = segmentedError(frozen)
% 512 time panels with 8 Gauss points each. Split at both interfaces and
% resolve a narrow neighborhood of the predicted threshold crossing.
% Pointwise gating, rather than the RH line, chooses each subnetwork.
g = frozen.gauss;
nt = 4096;
[t0,w0]=rule(8); np=nt/8;
t=reshape((t0+(0:np-1))/np,[],1); w=repmat(w0/np,np,1);
z=locate(g,t);
cut=sort([-ones(size(t)),.5*t,z,max(-1,z-3e-5),min(2,z+3e-5),2*ones(size(t))],2);
err2=0;
for j=1:size(cut,2)-1
    dx=cut(:,j+1)-cut(:,j);
    if j==1 || j==size(cut,2)-1
        [p,v]=rule(40);
    else
        [p,v]=rule(16);
    end
    X=cut(:,j)+dx*p'; T=t*ones(1,numel(p));
    wt=(w.*dx)*v';
    pts=[T(:),X(:)]; truth=double(X<.5*t);
    hi=gate(g,pts)>g.mid;
    pred=split_values(frozen,pts,hi);
    e2=(pred-truth(:)).^2;
    err2=err2+wt(:)'*e2;
end
% Integral of the exact solution squared over Q is 1+1/4.
relativeL2 = sqrt(err2/1.25);
end

function x=locate(g,t)
a=-ones(size(t)); b=2*ones(size(t));
for j=1:35
    x=(a+b)/2;
    high=gate(g,[t,x])>g.mid;
    a(high)=x(high); b(~high)=x(~high);
end
x=(a+b)/2;
end

function y=gate(g,X,rho)
if nargin<3, rho = @(z) exp(-z.^2/2); end
y=zeros(size(X,1),1);
for ib=1:4096:numel(y)
    ii=ib:min(ib+4095,numel(y));
    y(ii)=eval_gate(g,X(ii,:),rho);
end
end

function y=split_values(model,X,high)
y=zeros(size(X,1),1);
for k=1:2
    idx=find(high==k-1);
    for ib=1:4096:numel(idx)
        ii=idx(ib:min(ib+4095,numel(idx)));
        y(ii)=exp(-(X(ii,:)*model.W+model.b).^2/2)*model.a(:,k);
    end
end
end

function [p,v]=rule(n)
% GL rule on [0,1].
j=(1:n-1)'; u=j./sqrt(4*j.^2-1);
[V,D]=eig(diag(u,1)+diag(u,-1),'vector');
[p,idx]=sort((D+1)/2);
v=V(1,idx)'.^2;
assert(abs(sum(v)-1)<1e-12);
end

function y=eval_gate(g,X,rho)
% Smoothed Gaussian approximation before domain splitting.
B=exp(-(X*g.W+g.b).^2/2);
a=exp(-(g.grad(1,:).*(X(:,1)-g.C(:,1)')).^2/2);
c=exp(-(g.grad(2,:).*(X(:,2)-g.C(:,2)')).^2/2);
if nargin < 3
    d=exp(-(B*g.Ur*g.G-g.V.*g.G).^2/2);
else
    d=rho(B*g.Ur*g.G-g.V.*g.G);
end
y=B(:,g.I1)*g.a(g.I1)+a.*c.*d*g.a(g.I2);
end
