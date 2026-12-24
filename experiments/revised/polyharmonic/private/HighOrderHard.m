function [result, point_error] = HighOrderHard(k1, k2, P, seed, err_pt, err_wt, blocksize)
% Solve a 2P-th-order problem using boundary-lifting frequency search.

if nargin < 1 || isempty(k1)
    k1 = 0.5;
end
if nargin < 2 || isempty(k2)
    k2 = 10;
end
if nargin < 3 || isempty(P)
    P = 4;
end

validateattributes(k1, {'numeric'}, ...
    {'scalar', 'positive', 'finite'}, mfilename, 'k1');
validateattributes(k2, {'numeric'}, ...
    {'scalar', 'positive', 'finite'}, mfilename, 'k2');
validateattributes(P, {'numeric'}, ...
    {'scalar', 'integer', 'positive', 'finite'}, mfilename, 'P');

rng(seed);

activation = 'gaussian';
num_neuron = 3000;
num_inter_x = 66;
num_inter_y = 300;

left = -1;
right = 1;
max_frequency = max(k1, k2);
error_order = max(100, 24 * max_frequency);
Fs = max(100, 10 * max_frequency);

omega = 2 * pi * [k1, k2];
solu = @(x) ExactSolution(x, omega);
rhs = @(x) RightHandSide(x, omega, P);
correction_rhs = @(x) CorrectionRightHandSide( ...
    x, rhs, omega, P);

assert(size(err_pt, 1) == error_order^2 && numel(err_wt) == error_order^2);

startTime = tic;

grid_x_1d = linspace( ...
    left + 1e-10, right - 1e-10, num_inter_x);
grid_y_1d = linspace( ...
    left + 1e-10, right - 1e-10, num_inter_y);
[grid_x, grid_y] = meshgrid(grid_x_1d, grid_y_1d);
interior_points = [grid_x(:), grid_y(:)];

center = (left + right) / 2;
operator_probe = @(x, w) HardConstrainedFrequencyProbe( ...
    x, w, center, P, activation);
[r, frequency_info] = AdaptiveFrequencyBounds( ...
    correction_rhs, operator_probe, left, right, Fs);

m = num_neuron;
W = [unifrnd(-r(1), r(1), 1, m); ...
     unifrnd(-r(2), r(2), 1, m)];
centers = unifrnd(left, right, 2, m);
b = -sum(W .* centers, 1);

% Only assembly is blocked. The QR solve uses the entire original matrix.
if blocksize >= m
    [~, operator_basis_i] = PolyharmonicHardBasis( ...
        interior_points, W, b, P, activation);
else
    operator_basis_i = zeros(size(interior_points,1),m);
    for first = 1:blocksize:m
        cols = first:min(m,first+blocksize-1);
        [~, temp] = PolyharmonicHardBasis( ...
            interior_points, W(:,cols), b(cols), P, activation);
        operator_basis_i(:,cols) = temp;
    end
    clear temp
end
[~, operator_lifting_i] = BoundaryLifting( ...
    interior_points, omega, P);
interior_rhs = rhs(interior_points) - operator_lifting_i;

column_scale = sqrt(sum(operator_basis_i .^ 2, 1));
column_scale(column_scale <= eps) = 1;
scaled_coefficients = agrann.solve_output_layer( ...
    operator_basis_i ./ column_scale, interior_rhs);
coefficients = scaled_coefficients ./ column_scale.';

elapsed_time = toc(startTime);

clear operator_basis_i
lifting_err = BoundaryLifting(err_pt, omega, P);
basis_err = PolyharmonicHardBasis(err_pt, W, b, P, activation);
prediction = lifting_err + basis_err * coefficients;
exact_value = solu(err_pt);
point_error = prediction - exact_value;
relative_L2_error = sqrt(err_wt' * ...
    (prediction - exact_value) .^ 2 / ...
    (err_wt' * exact_value .^ 2));

result = struct('k', [k1, k2], 'P', P, ...
    'differential_order', 2 * P, ...
    'num_neuron', num_neuron, ...
    'num_inter', [num_inter_x, num_inter_y], ...
    'activation', activation, ...
    'frequency_search', 'boundary_lifting', ...
    'r', r(:).', ...
    'target_frequency', frequency_info.target_frequency, ...
    'selected_frequency', frequency_info.selected_frequency, ...
    'candidate_fft_count', frequency_info.candidate_fft_count, ...
    'elapsed_time', elapsed_time, ...
    'relative_L2_error', relative_L2_error);

fprintf(['target frequency = (%g, %g), selected frequency = (%g, %g), ' ...
    'candidate FFTs = %d\n'], ...
    frequency_info.target_frequency(1), ...
    frequency_info.target_frequency(2), ...
    frequency_info.selected_frequency(1), ...
    frequency_info.selected_frequency(2), ...
    frequency_info.candidate_fft_count);
fprintf('r = (%.6f, %.6f)\n', r(1), r(2));
fprintf('Frequency search = boundary_lifting\n');
fprintf('Elapsed time = %.6f seconds\n', elapsed_time);
fprintf('L2_relative_error = %e\n', relative_L2_error);
end

function values = ExactSolution(points, omega)
values = sin(omega(1) * points(:, 1)) .* ...
    sin(omega(2) * points(:, 2));
end

function values = RightHandSide(points, omega, P)
eigenvalue = sum(omega .^ 2) ^ P;
values = eigenvalue * ExactSolution(points, omega);
end

function values = CorrectionRightHandSide( ...
        points, rhs, omega, P)
[~, operator_lifting] = BoundaryLifting(points, omega, P);
values = rhs(points) - operator_lifting;
end

function values = HardConstrainedFrequencyProbe( ...
        points, w, center, P, activation)
candidate_b = -center * sum(w);
[~, values] = PolyharmonicHardBasis( ...
    points, w, candidate_b, P, activation);
end
