function [basis, operator_basis] = PolyharmonicHardBasis( ...
        points, W, b, P, activation)
% Evaluate Q^P*rho and the operator (-Delta)^P(Q^P*rho).

if nargin < 5
    activation = 'gaussian';
end

max_order = 2 * P;
qx = FactorDerivatives(points(:, 1), P, max_order);
qy = FactorDerivatives(points(:, 2), P, max_order);
z = points * W + b;
if nargout < 2
    % Quadrature only needs the function value, not its 2*P derivatives.
    rho = ActivationDerivatives(z, 0, activation);
else
    rho = ActivationDerivatives(z, max_order, activation);
end

basis = (qx{1} .* qy{1}) .* rho{1};

if nargout < 2
    return
end

state = cell(max_order + 1, max_order + 1, max_order + 1);
state{1, 1, 1} = ones(1, size(W, 2));
weight_norm2 = sum(W .^ 2, 1);

for iteration = 1 : P
    next_state = cell(max_order + 1, max_order + 1, max_order + 1);
    current_max = 2 * (iteration - 1);
    for derivative_x = 0 : current_max
        for derivative_y = 0 : current_max - derivative_x
            for derivative_rho = 0 : current_max - ...
                    derivative_x - derivative_y
                coefficient = state{derivative_x + 1, ...
                    derivative_y + 1, derivative_rho + 1};
                if isempty(coefficient)
                    continue
                end

                next_state = AddState(next_state, derivative_x + 2, ...
                    derivative_y, derivative_rho, coefficient);
                next_state = AddState(next_state, derivative_x, ...
                    derivative_y + 2, derivative_rho, coefficient);
                next_state = AddState(next_state, derivative_x + 1, ...
                    derivative_y, derivative_rho + 1, ...
                    2 * coefficient .* W(1, :));
                next_state = AddState(next_state, derivative_x, ...
                    derivative_y + 1, derivative_rho + 1, ...
                    2 * coefficient .* W(2, :));
                next_state = AddState(next_state, derivative_x, ...
                    derivative_y, derivative_rho + 2, ...
                    coefficient .* weight_norm2);
            end
        end
    end
    state = next_state;
end

operator_basis = zeros(size(points, 1), size(W, 2));
for derivative_rho = 0 : max_order
    polynomial_factor = zeros(size(points, 1), size(W, 2));
    remaining_order = max_order - derivative_rho;
    for derivative_x = 0 : remaining_order
        derivative_y = remaining_order - derivative_x;
        coefficient = state{derivative_x + 1, ...
            derivative_y + 1, derivative_rho + 1};
        if isempty(coefficient)
            continue
        end
        polynomial_factor = polynomial_factor + ...
            (qx{derivative_x + 1} .* qy{derivative_y + 1}) .* ...
            coefficient;
    end
    operator_basis = operator_basis + ...
        polynomial_factor .* rho{derivative_rho + 1};
end

operator_basis = (-1) ^ P * operator_basis;
end

function state = AddState(state, derivative_x, derivative_y, ...
        derivative_rho, value)
index = {derivative_x + 1, derivative_y + 1, derivative_rho + 1};
if isempty(state{index{:}})
    state{index{:}} = value;
else
    state{index{:}} = state{index{:}} + value;
end
end

function derivatives = FactorDerivatives(x, P, max_order)
% Derivatives of (1-x^2)^P on [-1,1].

coefficient = 1;
for factor = 1 : P
    coefficient = conv(coefficient, [-1, 0, 1]);
end

derivatives = cell(max_order + 1, 1);
for order = 0 : max_order
    derivatives{order + 1} = polyval(coefficient, x);
    if isscalar(coefficient)
        coefficient = 0;
    else
        coefficient = polyder(coefficient);
    end
end
end
