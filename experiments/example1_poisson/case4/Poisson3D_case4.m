function z = Poisson3D_case4(num_neuron, num_neuron_add, makePlot, solver)
%POISSON3D_CASE4 Example 1, Case 4. Return [initial L2, final L2, pruned].
%   With no arguments use both widths 2000 and draw Figure 11.
%   The default 'dense' solves each full system with linsolve (Table 8).
%   'incremental' uses block QR to limit memory at both stages. It keeps
%   every collocation row but may give different roundoff or rank decisions.
if nargin < 1, num_neuron = 2000; end
if nargin < 2, num_neuron_add = 2000; end
if nargin < 3, makePlot = true; end
if nargin < 4, solver = 'dense'; end
solver = validatestring(solver,{'dense','incremental'});
seedState = rng;
cleanup = onCleanup(@()rng(seedState));
rng(1,'twister')

m1 = num_neuron;
eta = 5000;
S = 120;
block = 2048;
g = agrann.wavelet_basis_normalized(0);
[pt,wt] = agrann.gauss_legendre_3d(40,0,1,0,1);
[pti,ptb] = agrann.uniform_points(3,0,1,80,40);
n = size(pti,1);
W = unifrnd(-5,5,3,m1);
b = -sum(unifrnd(0,1,3,m1).*W,1);
F = [agrann.problems.poisson_spherical_shell_forcing(pti,S); ...
     eta*agrann.problems.poisson_spherical_shell_solution(ptb,S)];
base = struct('W',W,'b',b,'normW2',sum(W.^2,1),'eta',eta,'pti',pti,'ptb',ptb,'F',F);
Ur_old = solve_stage(base,[],solver);
retained = find(Ur_old~=0);
pruned = find(Ur_old==0);
mp = numel(pruned);
m2 = max(num_neuron_add,mp);
M = numel(retained)+m2;
added = [pruned; (m1+1:M)'];
lhs = zeros(n,1);
for first = 1:block:n
    i = first:min(first+block-1,n);
    v = tanh(pti(i,:)*W+b);
    lhs(i) = (-base.normW2.*(-2*v.*(1-v.^2)))*Ur_old;
end
[~,I] = sort(abs(lhs-F(1:n)));
I = I(end-m2+1:end);
centers = pti(I,:);
H = unifrnd(-8,8,3,m2);
G = sqrt(sum(H.^2,1));
V = (tanh(centers*W+b)*Ur_old)';
fprintf('Example 1 Case 4, m1=%d, pruned=%d, m2=%d\n',m1,mp,m2);
layer = struct('centers',centers,'H',H,'G',G,'V',V,'a0',Ur_old, ...
               'lhs',lhs,'added',added,'M',M);
Ur = solve_stage(base,layer,solver);
save(agrann.result_file('example1_poisson_case4','UUU.mat'),'Ur','Ur_old')

exact = agrann.problems.poisson_spherical_shell_solution(pt,S);
initial = zeros(size(exact));
grown = zeros(size(exact));
for first = 1:block:size(pt,1)
    i = first:min(first+block-1,size(pt,1));
    phi = tanh(pt(i,:)*W+b);
    initial(i) = phi*Ur_old;
    psi = grown_basis(pt(i,:),initial(i),H,G,V,centers,g);
    grown(i) = phi(:,retained)*Ur(retained)+psi*Ur(added);
end
norm2 = wt'*exact.^2;
z = [sqrt((wt'*(initial-exact).^2)/norm2),sqrt((wt'*(grown-exact).^2)/norm2),mp];
fprintf('Relative L2 before and after growth: %.8e, %.8e\n',z(1),z(2));
if ~makePlot, return; end
X = reshape(pt(:,1),40,40,40);
Y = reshape(pt(:,2),40,40,40);
Z = reshape(pt(:,3),40,40,40);
panel = figure('Units','centimeter','Position',[5 5 30 15],'Renderer','painters');
subplot(2,3,1)
Draw3D(X,Y,Z,exact)
title('exact solution')
subplot(2,3,2)
Draw3D(X,Y,Z,initial)
title('numerical solution')
subplot(2,3,3)
Draw3D(X,Y,Z,abs(initial-exact))
title('absolute error')
subplot(2,3,4)
scatter3(centers(:,1),centers(:,2),centers(:,3),20,'red')
set(gca,'FontSize',10,'FontWeight','bold','linewidth',1)
axis equal
axis([0 1 0 1 0 1])
title('error-indicator points')
subplot(2,3,5)
Draw3D(X,Y,Z,grown)
title('numerical solution')
subplot(2,3,6)
Draw3D(X,Y,Z,abs(grown-exact))
title('absolute error')
print(panel,agrann.figure_file('ex1_case4.eps'),'-depsc2')
end

function coeff = solve_stage(base,layer,solver)
% Keep the collocation order (interior then boundary) and replace any
% pruned columns before appending the remaining second-layer features.
dense = strcmp(solver,'dense');
n = size(base.pti,1);
nRows = numel(base.F);
m1 = size(base.W,2);
M = m1;
if ~isempty(layer), M = layer.M; end
if dense
    stride = nRows;
else
    stride = 32768;
    R = zeros(0,M+1);
end
block = 2048;
for baseRow = 1:stride:nRows
    rows = baseRow:min(baseRow+stride-1,nRows);
    if dense
        B = zeros(nRows,M);
        offset = 0;
    else
        offset = size(R,1);
        B = zeros(offset+numel(rows),M+1);
        B(1:offset,:) = R;
        B(offset+1:end,end) = base.F(rows);
    end
    for first = 1:block:numel(rows)
        j = first:min(first+block-1,numel(rows));
        i = rows(j);
        % The block size divides both 80^3 and stride in the incremental
        % solve. In both solvers, no inner block crosses
        % the boundary between interior and Dirichlet rows.
        if i(1) <= n
            v = tanh(base.pti(i,:)*base.W+base.b);
            B(offset+j,1:m1) = -base.normW2.*(-2*v.*(1-v.^2));
            if ~isempty(layer)
                B(offset+j,layer.added) = grown_laplacian(base,layer,i,v);
            end
        else
            x = base.ptb(i-n,:);
            v = tanh(x*base.W+base.b);
            B(offset+j,1:m1) = base.eta*v;
            if ~isempty(layer)
                g = agrann.wavelet_basis_normalized(0);
                B(offset+j,layer.added) = base.eta*grown_basis(x,v*layer.a0, ...
                    layer.H,layer.G,layer.V,layer.centers,g);
            end
        end
    end
    if ~dense
        R = qr(B,'econ');
        clear B
    end
end
if dense
    coeff = agrann.solve_output_layer(B,base.F);
else
    % Use the uncompressed row count in the tolerance, as in Case 6.
    [Q,T,perm] = qr(R(:,1:M),'econ','vector');
    rankA = sum(abs(diag(T)) > nRows*eps*abs(T(1,1)));
    coeff = zeros(M,1);
    coeff(perm(1:rankA)) = T(1:rankA,1:rankA) \ (Q(:,1:rankA)'*R(:,end));
end
end

function A = grown_laplacian(base,layer,i,v)
% Negative Laplacian of the solution-dependent Gaussian with three
% spatial factors, with all derivatives evaluated on this block.
[g,dg,d2g] = agrann.wavelet_basis_normalized(0);
x = base.pti(i,:);
W = base.W;
H = layer.H;
G = layer.G;
centers = layer.centers;
D = 1-v.^2;
dx = (D.*W(1,:))*layer.a0;
dy = (D.*W(2,:))*layer.a0;
dz = (D.*W(3,:))*layer.a0;
tx = H(1,:).*(x(:,1)-centers(:,1)');
ty = H(2,:).*(x(:,2)-centers(:,2)');
tz = H(3,:).*(x(:,3)-centers(:,3)');
X = g(tx); Y = g(ty); Z = g(tz);
t = v*layer.a0*G-layer.V.*G;
dt = dg(t); ddt = d2g(t);
A = -X.*Y.*Z.*(ddt.*(G.*dx).^2 + ddt.*(G.*dy).^2 + ...
    ddt.*(G.*dz).^2 + dt.*G.*(-layer.lhs(i))) - ...
    2*H(1,:).*dg(tx).*Y.*Z.*dt.*G.*dx - ...
    2*H(2,:).*dg(ty).*X.*Z.*dt.*G.*dy - ...
    2*H(3,:).*dg(tz).*X.*Y.*dt.*G.*dz - ...
    H(1,:).^2.*d2g(tx).*Y.*Z.*g(t) - ...
    H(2,:).^2.*d2g(ty).*X.*Z.*g(t) - ...
    H(3,:).^2.*d2g(tz).*X.*Y.*g(t);
end

function psi = grown_basis(x,v,H,G,V,centers,g)
psi = g(H(1,:).*(x(:,1)-centers(:,1)')).* ...
      g(H(2,:).*(x(:,2)-centers(:,2)')).* ...
      g(H(3,:).*(x(:,3)-centers(:,3)')).*g(v*G-V.*G);
end
