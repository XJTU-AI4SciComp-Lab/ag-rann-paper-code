function [summary, perSeed] = run_poisson(seeds)
%RUN_POISSON Example 1, Case 2, Table 4. Default: five paired seeds.
%   [summary, perSeed] = run_poisson(1) runs all four models on one seed.
if nargin < 1, seeds = 1:5; end
validateattributes(seeds, {'numeric'}, {'vector','positive','integer','nonempty','finite'});
assert(numel(unique(seeds)) == numel(seeds),'Each seed must be distinct.');
priorWarnings = warning;
resetWarnings = onCleanup(@()warning(priorWarnings)); %#ok<NASGU>
warning('off','MATLAB:rankDeficientMatrix');
original = rng;
cleanup = onCleanup(@()rng(original));
[pt,wt] = agrann.gauss_legendre_2d(100,0,1,0,1);
exact = agrann.problems.poisson_sharp_solution(pt,120);
modes = ["gradient";"joint5";"joint10";"joint20"];
scales = [NaN;5;10;20];
perSeed = table();
errors = zeros(numel(modes),numel(seeds));
for j = 1:numel(seeds)
    seed = seeds(j);
    p = prepare(seed);
    centers = p.centers;
    test = tanh(pt*p.W+p.b);
    val = test*p.a0;
    initial = relerr(val,exact,wt);
    % Keep all first-stage quantities fixed. Scale a single draw Z for
    % both the solution-value and the spatial factors of each Gaussian.
    for k = 1:numel(modes)
        if k == 1
            h = p.grad;
        else
            h = scales(k)*p.Z;
        end
        q = sqrt(sum(h.^2,1));
        A = assemble(p,h,q);
        coeff = agrann.solve_output_layer(A,p.F);
        clear A
        phi = exp(-(h(1,:).*(pt(:,1)-centers(:,1)')).^2/2).* ...
              exp(-(h(2,:).*(pt(:,2)-centers(:,2)')).^2/2).*exp(-(val*q-p.V.*q).^2/2);
        y = test(:,p.idx)*coeff(p.idx)+phi*coeff(p.idx2);
        e = relerr(y,exact,wt);
        assert(isfinite(e),'Nonfinite Poisson error for seed %d.',seed);
        errors(k,j) = e;
        row = table(seed,modes(k),scales(k),initial,e, ...
            'VariableNames',{'seed','mode','r','e_initial','e_final'});
        perSeed = [perSeed; row]; %#ok<AGROW>
        fprintf('Seed %d %s  relative L2 = %.10g\n',seed,modes(k),e)
    end
    writetable(perSeed,agrann.result_file('poisson_sensitivity','per_seed.csv'));
    clear p
end
summary = table(modes,median(errors,2),min(errors,[],2),max(errors,[],2), ...
    'VariableNames',{'mode','e_median','e_min','e_max'});
writetable(summary,agrann.result_file('poisson_sensitivity','sensitivity.csv'));
disp(summary)
end

function p=prepare(seed)
% Keep the ordering and individual helper functions from Poisson2D_case2.m.
rng(seed,'twister'); m=1000; eta=3000;
W=unifrnd(-15,15,2,m); b=-sum(unifrnd(0,1,2,m).*W,1);
[pi,pb]=agrann.uniform_points(2,0,1,300,3000);
v=tanh(pi*W+b);
D2=sum(W.^2,1).*(-2*v.*(1-v.^2));
Ai=-D2;
Ab=tanh(pb*W+b);
Fi=agrann.problems.poisson_sharp_forcing(pi,120);
F=[Fi;eta*agrann.problems.poisson_sharp_solution(pb,120)];
a0=agrann.solve_output_layer([Ai;eta*Ab],F);
cut=find(a0==0);
idx2=[cut;(m+1:2*m-length(cut))'];
idx=find(a0~=0);
[~,I]=sort(abs(Ai*a0-Fi)); I=I(end-m+1:end);
centers=pi(I,:);
D=1-tanh(centers*W+b).^2;
grad=[(repmat(W(1,:),m,1).*D)*a0 (repmat(W(2,:),m,1).*D)*a0]';
Z=unifrnd(-1,1,2,m);
V=(v(I,:)*a0)';
p=struct('a0',a0,'W',W,'b',b,'idx',idx,'idx2',idx2,'centers',centers,'Z',Z,'grad',grad,'V',V,...
    'pi',pi,'pb',pb,'eta',eta,'F',F,'Ai',Ai(:,idx),'Ab',Ab(:,idx),'ui',v*a0,'ub',Ab*a0,'lap',D2*a0);
v=1-v.^2;
p.dx=(W(1,:).*v)*a0; p.dy=(W(2,:).*v)*a0;
end

function A=assemble(p,H,G)
% Block assembly changes neither row/column order nor the single dense QR.
[a,d1,d2]=agrann.wavelet_basis(0);
n=size(p.pi,1); nB=size(p.pb,1);
A=zeros(n+nB,numel(p.idx)+numel(p.idx2));
A(1:n,p.idx)=p.Ai;
A(n+1:end,p.idx)=p.eta*p.Ab;
for start=1:6000:n
    k=start:min(start+5999,n);
    x=H(1,:).*(p.pi(k,1)-p.centers(:,1)');
    y=H(2,:).*(p.pi(k,2)-p.centers(:,2)');
    X=a(x); Y=a(y);
    z=p.ui(k)*G-p.V.*G;
    dz=d1(z).*G;
    A(k,p.idx2)=-X.*Y.*(d2(z).*G.^2.*(p.dx(k).^2+p.dy(k).^2)+dz.*p.lap(k)) ...
        -2*dz.*(H(1,:).*d1(x).*Y.*p.dx(k)+X.*H(2,:).*d1(y).*p.dy(k)) ...
        -a(z).*(H(1,:).^2.*d2(x).*Y+X.*H(2,:).^2.*d2(y));
end
B=a(H(1,:).*(p.pb(:,1)-p.centers(:,1)')).*a(H(2,:).*(p.pb(:,2)-p.centers(:,2)')).*a(p.ub*G-p.V.*G);
A(n+1:end,p.idx2)=p.eta*B;
end

function e=relerr(y,u0,wt)
e=sqrt((wt'*(y-u0).^2)/(wt'*u0.^2));
end
