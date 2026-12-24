function A = poisson_layer_system(A,pti,ptb,eta,centers,cols,H,G,V,ui,ub,dx,dy,lap,local)
%POISSON_LAYER_SYSTEM Assemble the added columns for 2-D Poisson problems.
% The first hidden layer has already been contracted with its output
% coefficients. ui, ub, dx, dy and lap are the resulting solution values,
% first derivatives and Laplacian. Preserve matrix column order and do a
% single dense solve after all new features have been assembled.
if nargin < 15, local = true; end
[g,dg,d2g] = agrann.wavelet_basis(0);
if local
    a = g; da = dg; d2a = d2g;
else
    % Retain the Gaussian in solution space without a spatial window.
    [a,da,d2a] = agrann.wavelet_basis(-1);
end
n = size(pti,1);
if max(cols) > size(A,2), A(:,max(cols)) = 0; end
block = 128;
for first = 1:block:numel(cols)
    j = first:min(first+block-1,numel(cols));
    gx = H(1,j);
    gy = H(2,j);
    tx = gx.*(pti(:,1)-centers(j,1)');
    ty = gy.*(pti(:,2)-centers(j,2)');
    wx = a(tx);
    wy = a(ty);
    t = ui*G(j)-V(j).*G(j);
    dt = dg(t).*G(j);
    A(1:n,cols(j)) = -wx.*wy.* ...
        (d2g(t).*G(j).^2.*(dx.^2+dy.^2)+dt.*lap) - ...
        2*dt.*(gx.*da(tx).*wy.*dx+wx.*gy.*da(ty).*dy) - ...
        g(t).*(gx.^2.*d2a(tx).*wy + wx.*gy.^2.*d2a(ty));
    boundary = a(gx.*(ptb(:,1)-centers(j,1)')).* ...
        a(gy.*(ptb(:,2)-centers(j,2)')).*g(ub*G(j)-V(j).*G(j));
    A(n+1:end,cols(j)) = eta*boundary;
end
end
