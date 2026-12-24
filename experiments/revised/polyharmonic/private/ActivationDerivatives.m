function derivatives = ActivationDerivatives(z, max_order, activation)
% Return activation derivatives from order zero through max_order.

switch activation
    case 'gaussian'
        derivatives = GaussianDerivatives(z, max_order);
    case 'tanh'
        derivatives = TanhDerivatives(z, max_order);
    otherwise
        error('ActivationDerivatives:UnknownActivation', ...
            'Unknown activation function: %s.', activation);
end
end

function derivatives = TanhDerivatives(z, max_order)
% Generate tanh derivatives using derivative polynomials.

tanh_z = tanh(z);
derivatives = cell(max_order + 1, 1);
coefficient = [1, 0];

for order = 0 : max_order
    derivatives{order + 1} = polyval(coefficient, tanh_z);
    if order < max_order
        coefficient = conv([-1, 0, 1], polyder(coefficient));
    end
end
end
