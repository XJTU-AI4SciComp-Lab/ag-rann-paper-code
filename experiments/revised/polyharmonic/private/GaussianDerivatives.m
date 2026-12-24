function derivatives = GaussianDerivatives(z, max_order)
% Return Gaussian derivatives from order zero through max_order.

derivatives = cell(max_order + 1, 1);
derivatives{1} = exp(-z .^ 2 / 2);
if max_order == 0
    return
end

derivatives{2} = -z .* derivatives{1};
for order = 1 : max_order - 1
    derivatives{order + 2} = -z .* derivatives{order + 1} - ...
        order * derivatives{order};
end
end
