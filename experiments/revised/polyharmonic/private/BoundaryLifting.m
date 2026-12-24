function [lifting, operator_lifting] = BoundaryLifting( ...
        points, omega, P)
% Hermite lifting on [-1,1]^2 of boundary derivatives through order P-1.

max_order = 2 * P;
coefficient_x = HermiteSineCoefficients(omega(1), P);
coefficient_y = HermiteSineCoefficients(omega(2), P);

hx = CenteredPolynomialDerivatives( ...
    coefficient_x, points(:, 1), max_order);
hy = CenteredPolynomialDerivatives( ...
    coefficient_y, points(:, 2), max_order);
sx = SineDerivatives(points(:, 1), omega(1), max_order);
sy = SineDerivatives(points(:, 2), omega(2), max_order);

lifting = hx{1} .* sy{1} + sx{1} .* hy{1} - hx{1} .* hy{1};

if nargout < 2
    return
end

operator_lifting = zeros(size(points, 1), 1);
for laplacian_x = 0 : P
    derivative_x = 2 * laplacian_x;
    derivative_y = 2 * (P - laplacian_x);
    mixed_derivative = ...
        hx{derivative_x + 1} .* sy{derivative_y + 1} + ...
        sx{derivative_x + 1} .* hy{derivative_y + 1} - ...
        hx{derivative_x + 1} .* hy{derivative_y + 1};
    operator_lifting = operator_lifting + ...
        nchoosek(P, laplacian_x) * mixed_derivative;
end
operator_lifting = (-1) ^ P * operator_lifting;
end

function coefficient = HermiteSineCoefficients(omega, P)
% Degree-(2P-1) polynomial matching endpoint derivatives through order P-1.

degree = 2 * P - 1;
matrix = zeros(2 * P, degree + 1);
value = zeros(2 * P, 1);
row = 0;

for endpoint = [-1, 1]
    centered_endpoint = endpoint;
    for derivative_order = 0 : P - 1
        row = row + 1;
        for polynomial_order = derivative_order : degree
            matrix(row, polynomial_order + 1) = ...
                factorial(polynomial_order) / ...
                factorial(polynomial_order - derivative_order) * ...
                centered_endpoint ^ ...
                (polynomial_order - derivative_order);
        end
        value(row) = omega ^ derivative_order * ...
            sin(omega * endpoint + derivative_order * pi / 2);

        row_scale = max(abs(matrix(row, :)));
        matrix(row, :) = matrix(row, :) / row_scale;
        value(row) = value(row) / row_scale;
    end
end

coefficient = matrix \ value;
end

function derivatives = CenteredPolynomialDerivatives( ...
        coefficient, x, max_order)
degree = numel(coefficient) - 1;
centered_x = x;
derivatives = cell(max_order + 1, 1);

for derivative_order = 0 : max_order
    value = zeros(size(x));
    for polynomial_order = derivative_order : degree
        value = value + coefficient(polynomial_order + 1) * ...
            factorial(polynomial_order) / ...
            factorial(polynomial_order - derivative_order) .* ...
            centered_x .^ (polynomial_order - derivative_order);
    end
    derivatives{derivative_order + 1} = value;
end
end

function derivatives = SineDerivatives(x, omega, max_order)
derivatives = cell(max_order + 1, 1);
for derivative_order = 0 : max_order
    derivatives{derivative_order + 1} = ...
        omega ^ derivative_order * ...
        sin(omega * x + derivative_order * pi / 2);
end
end
