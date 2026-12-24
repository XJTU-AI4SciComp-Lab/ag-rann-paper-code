function [errors, I, errorField, normWeights] = Poisson2D(configuration, makePlot, seed)
% Example 1, Case 5. Select 'ring4', 'ring16' or 'grid8' for Table 9.
% errors gives the relative L2 errors before and after layer growth.
% I contains the interior grid indices used as centers for the new layer.
if nargin < 1, configuration = 'ring16'; end
if nargin < 2, makePlot = true; end
if nargin < 3, seed = 1; end

num_inter = 300;
num_bound = 3000; % per side
num_neuron = 500;
r_neuron = 10;
dimension = 2;
penalty_bound_init = 1000;
num_neuron_add = 3500;
grad_random = 20;
scale1 = 1;
scale2 = 1;
left = -1;
right = 1;

switch configuration
    case {'ring4','ring16'}
        if strcmp(configuration,'ring4')
            peak = 4;
        else
            peak = 16;
        end
        solu = @(x)agrann.problems.poisson_gaussian_ring_solution(x, peak);
        rhs = @(x)agrann.problems.poisson_gaussian_ring_forcing(x, peak);
    case 'grid8'
        % Table 9 and Figure 14 use centers -1 + (2*p-1)/8, p = 1,...,8.
        solu = @(x)agrann.problems.poisson_gaussian_grid_solution(x, 8);
        rhs = @(x)agrann.problems.poisson_gaussian_grid_forcing(x, 8);
    otherwise
        error('Poisson2D:Configuration','Expected ring4, ring16 or grid8.')
end

rng(seed,'twister')
tic

ni = num_inter;
nb = num_bound;
m = num_neuron;
m_add = num_neuron_add;
r = r_neuron;
d = dimension;
eta0 = penalty_bound_init;

atv1 = @(x)tanh(x);
diff1_atv1 = @(x) 1 - tanh(x) .^ 2;
diff2_atv1 = @(x) - 2 * tanh(x) .* (1 - tanh(x) .^ 2);

atv0 = agrann.wavelet_basis(0);
atv2 = agrann.wavelet_basis(0);

[err_pt, err_wt] = agrann.gauss_legendre_2d(100, left, right, left, right);

W = unifrnd(-r, r, d, m);
b = unifrnd(left, right, d, m);
b = - sum(b .* W, 1);

[pti, ptb] = agrann.uniform_points(2, left, right, ni, nb);
ni = size(pti, 1);

V_atv1 = atv1(pti * W + b);
V_diff2_atv1 = sum(W .^ 2, 1) .* diff2_atv1(pti * W + b);

U_err = solu(err_pt);
V_err1 = atv1(err_pt * W + b);

Ai = - V_diff2_atv1;
clear V_diff2_atv1
Fi = rhs(pti);

Ab = atv1(ptb * W + b);
Fb = solu(ptb);

A = [Ai; eta0 * Ab];
F = [Fi; eta0 * Fb];

Ur = agrann.solve_output_layer(A, F);

err_point = V_err1 * Ur - U_err;
err_L2_rel = sqrt(err_wt' * err_point .^ 2 / (err_wt' * U_err .^ 2));
err_Linf_rel = max(abs(err_point)) / max(abs(U_err));

fprintf('L2_relative_error = %e, ', err_L2_rel);
fprintf('Linf_relative_error = %e\n', err_Linf_rel);
errors(1) = err_L2_rel;

if makePlot
    [X, Y] = meshgrid(linspace(left, right, 300));

    V = atv1([X(:) Y(:)] * W + b) * Ur;

    figure('Units', 'centimeter', 'Position', [5 5 30 15]);
    set(gcf, 'renderer', 'painters')

    subplot(2, 3, 1)
    agrann.visualization.draw_2d(X, Y, solu([X(:) Y(:)]));
    title('exact solution')
    subplot(2, 3, 2)
    agrann.visualization.draw_2d(X, Y, V);
    title('numerical solution')
    subplot(2, 3, 3)
    agrann.visualization.draw_2d(X, Y, abs(V - solu([X(:) Y(:)])));
    title('absolute error')
end

I2 = find(Ur == 0);
m2 = size(I2, 1);
fprintf('pruned = %d\n', m2);

if m2 < m_add
    I2 = [I2; (m + 1 : m + m_add - m2)'];
    m = m + m_add - m2;
    m2 = m_add;
end

I1 = (1 : m)';
I1(ismember(I1, I2)) = [];

[~, I] = sort(abs(Ai(1 : ni, :) * Ur - Fi(1 : ni)));
I = I(end - m2 + 1:end);
if makePlot
    subplot(2, 3, 4)
    scatter(pti(I, 1), pti(I, 2), 20, 'red')
    axis([left right left right])
    axis square
    title('error-indicator points')
end

if grad_random == 0
    grad = scale1 * [repmat(W(1, :), m2, 1) .* diff1_atv1(pti(I, :) * W + b) * Ur ...
            repmat(W(2, :), m2, 1) .* diff1_atv1(pti(I, :) * W + b) * Ur]';
else
    grad = unifrnd(-grad_random, grad_random, d, m2);
end

G = sqrt(sum(grad .^ 2, 1));
V = (V_atv1(I, :) * Ur)';

grad = scale2 * grad;
lap = -(Ai*Ur);
clear Ai

% Contract the first-layer derivatives before building the grown system.
ui = V_atv1*Ur;
ub = Ab*Ur;
clear V_atv1 Ab
D = diff1_atv1(pti*W+b);
dx = (W(1,:).*D)*Ur;
dy = (W(2,:).*D)*Ur;
clear D
A = agrann.poisson_layer_system(A,pti,ptb,eta0,pti(I,:),I2,grad,G,V, ...
    ui,ub,dx,dy,lap,true);
fprintf('Solving %d by %d system with %d new features.\n',size(A,1),size(A,2),m2);
Ur_old = Ur;
Ur = agrann.solve_output_layer(A, F);
clear A

V_err2 = atv2(V_err1 * Ur_old * G - V .* G);
err_point = V_err1(:, I1) * Ur(I1) + atv0(grad(1, :) .* (err_pt(:, 1) - pti(I, 1)')) .* atv0(grad(2, :) .* (err_pt(:, 2) - pti(I, 2)')) .* V_err2 * Ur(I2) - U_err;
err_L2_rel = sqrt(err_wt' * err_point .^ 2 / (err_wt' * U_err .^ 2));
err_Linf_rel = max(abs(err_point)) / max(abs(U_err));

fprintf('L2_relative_error = %e, ', err_L2_rel);
fprintf('Linf_relative_error = %e\n', err_Linf_rel);
errors(2) = err_L2_rel;
% Reuse the original quadrature for the error of the pointwise mean.
if nargout > 2
    errorField = err_point;
    normWeights = err_wt / (err_wt' * U_err.^2);
end

if makePlot
    pts = [X(:) Y(:)];
    Z = zeros(size(pts,1),1);
    for first = 1:2000:size(pts,1)
        k = first:min(first+1999,size(pts,1));
        phi = atv1(pts(k,:) * W + b);
        Z(k) = phi(:,I1) * Ur(I1) + ...
            atv0(grad(1,:) .* (pts(k,1) - pti(I,1)')) .* ...
            atv0(grad(2,:) .* (pts(k,2) - pti(I,2)')) .* ...
            atv2(phi * Ur_old * G - V .* G) * Ur(I2);
    end
    subplot(2,3,5)
    agrann.visualization.draw_2d(X,Y,Z)
    title('numerical solution')
    subplot(2,3,6)
    agrann.visualization.draw_2d(X,Y,abs(Z - solu(pts)))
    title('absolute error')
    panel = find(strcmp(configuration,{'ring4','ring16','grid8'}));
    name = sprintf('ex4_case%d.eps',panel);
    if seed ~= 1, name = sprintf('ex4_case%d_seed%d.eps',panel,seed); end
    print(agrann.figure_file(name),'-depsc2')
end
toc
end
