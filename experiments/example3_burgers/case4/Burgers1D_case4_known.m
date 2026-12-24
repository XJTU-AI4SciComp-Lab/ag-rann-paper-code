function err_L2_rel = Burgers1D_case4_known(makeFigure)
%BURGERS1D_CASE4_KNOWN Reference with prescribed shock x=t/2 (Figure 21).
if nargin<1, makeFigure=true; end
oldrng = rng;
restoreRng = onCleanup(@()rng(oldrng)); %#ok<NASGU>
oldwarnings = warning;
restoreWarnings = onCleanup(@()warning(oldwarnings)); %#ok<NASGU>
warning('off','MATLAB:rankDeficientMatrix');
warning('off','MATLAB:nearlySingularMatrix');

num_inter = 200;
num_bound = 200;
num_neuron = 1000;
r_neuron = 15;
dimension = 2;
penalty_bound_init = 20;
max_it = [10, 0, 2, 0];

rng(1)

solu = @(x)agrann.problems.burgers_step_solution(x);
rhs = @agrann.problems.zero_forcing;

left = 0;
right = 1;
bottom = -1;
top = 2;

flux = @(v) 0.5 * v .^ 2;
uL0 = 1;
uR0 = 0;
s_RH = (flux(uL0) - flux(uR0)) / (uL0 - uR0);

ni = num_inter;
nb = num_bound;
m = num_neuron;
r = r_neuron;
d = dimension;
eta0 = penalty_bound_init;

atv1 = @(x)tanh(x);
diff1_atv1 = @(x) 1 - tanh(x) .^ 2;

[err_pt, err_wt] = agrann.gauss_legendre_2d(100, left, right, top, bottom);

W = unifrnd(-r, r, d, m);
b = [unifrnd(left, right, 1, m); unifrnd(bottom, top, 1, m)];
b = - sum(b .* W, 1);

eps = 1e-10;
ptt1 = linspace(left + eps, right - eps, (right - left) / (top - bottom) * ni);
ptt2 = linspace(bottom + eps, top - eps, ni);
[pttx, ptty] = meshgrid(ptt1, ptt2);
pti = [pttx(:) ptty(:)];
ptt1 = linspace(left, right, (right - left) / (top - bottom) * nb)';
ptb = [[ptt1 bottom*ones(size(ptt1))];
       [zeros(nb, 1) linspace(bottom, top, nb)']];

U_err = solu(err_pt);
V_err = atv1(err_pt * W + b);

[X, Y] = meshgrid(linspace(left, right, 300), linspace(bottom, top, 500));

U_plt = solu([X(:) Y(:)]);

Fi0 = rhs(pti);

Ab = atv1(ptb * W + b);
Fb = solu(ptb);

Ur = zeros(m, 1);

V_atv1 = atv1(pti * W + b);
V_diff1_atv1 = diff1_atv1(pti * W + b);
V_diff1_atv1_1 = W(1, :) .* V_diff1_atv1;
V_diff1_atv1_2 = W(2, :) .* V_diff1_atv1;

for i = 1 : max_it(1)
    Ai = V_diff1_atv1_1 + V_atv1 * Ur .* V_diff1_atv1_2;

    A = [Ai; eta0 * Ab];
    F = [Fi0; eta0 * Fb];

    Ur = agrann.solve_output_layer(A, F);

    err_point = V_err * Ur - U_err;
    err_L2_rel = sqrt(err_wt' * err_point .^ 2 / (err_wt' * U_err .^ 2));
    err_Linf_rel = max(abs(err_point)) / max(abs(U_err));

    fprintf('L2_relative_error = %e, ', err_L2_rel);
    fprintf('Linf_relative_error = %e\n', err_Linf_rel);

end

Ii1 = pti(:, 2) > s_RH * pti(:, 1);
Ii2 = pti(:, 2) < s_RH * pti(:, 1);
Ib1 = ptb(:, 2) > s_RH * ptb(:, 1);
Ib2 = ptb(:, 2) < s_RH * ptb(:, 1);
Ie1 = err_pt(:, 2) > s_RH * err_pt(:, 1);
Ie2 = err_pt(:, 2) < s_RH * err_pt(:, 1);
Ip1 = Y(:) > s_RH * X(:);
Ip2 = Y(:) < s_RH * X(:);

Ur = [Ur; Ur];

V_atv1 = atv1(pti * W + b);
V_diff1_atv1 = diff1_atv1(pti * W + b);
V_diff1_atv1_1 = W(1, :) .* V_diff1_atv1;
V_diff1_atv1_2 = W(2, :) .* V_diff1_atv1;
V_atv1 = blkdiag(V_atv1(Ii1, :), V_atv1(Ii2, :));
V_diff1_atv1_1 = blkdiag(V_diff1_atv1_1(Ii1, :), V_diff1_atv1_1(Ii2, :));
V_diff1_atv1_2 = blkdiag(V_diff1_atv1_2(Ii1, :), V_diff1_atv1_2(Ii2, :));

Fi0 = [rhs(pti(Ii1, :)); rhs(pti(Ii2, :))];

Ab = atv1(ptb * W + b);
Ab = blkdiag(Ab(Ib1, :), Ab(Ib2, :));
Fb = [solu(ptb(Ib1, :)); solu(ptb(Ib2, :))];

N_RH = 200;
eta_RH = eta0;
t_RH = linspace(left + eps, right - eps, N_RH)';
x_RH = s_RH * t_RH;
pt_RH = [t_RH, x_RH];
B_RH = atv1(pt_RH * W + b);
A_RH = [B_RH, B_RH];
F_RH = 2 * s_RH * ones(N_RH, 1);

for i = 1 : max_it(3)
    Ai = V_diff1_atv1_1 + V_atv1 * Ur .* V_diff1_atv1_2;

    A = [Ai; eta0 * Ab; eta_RH * A_RH];
    F = [Fi0; eta0 * Fb; eta_RH * F_RH];

    Ur = agrann.solve_output_layer(A, F);

    V = - U_err;
    V(Ie1) = V(Ie1) + V_err(Ie1, :) * Ur(1 : m);
    V(Ie2) = V(Ie2) + V_err(Ie2, :) * Ur(m + 1: 2 * m);

    err_L2_rel = sqrt(err_wt' * V .^ 2 / (err_wt' * U_err .^ 2));
    fprintf('L2_relative_error = %e\n', err_L2_rel);

end

if ~makeFigure, return; end
V_plt = atv1([X(:) Y(:)] * W + b);
V = - U_plt;
V(Ip1) = V(Ip1) + V_plt(Ip1, :) * Ur(1 : m);
V(Ip2) = V(Ip2) + V_plt(Ip2, :) * Ur(m + 1: 2 * m);

gcf = figure('Units', 'centimeter', 'Position', [5 5 45 10]);
set(gcf, 'renderer', 'painters')

subplot(1, 3, 1)
Draw2D(X, Y, U_plt);
subplot(1, 3, 2)
Draw2D(X, Y, V + U_plt);
subplot(1, 3, 3)
surf(X, Y, reshape(abs(V), size(X, 1), size(X, 2)), EdgeColor = 'none');
set(gca,'FontSize',10,'FontWeight','bold','linewidth',1)
axis square
view(2)
colorbar

print(agrann.figure_file('ex3_case4_known.eps'), '-depsc2')

end
