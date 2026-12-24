function results = run_afcm(cases, totalWidths)
%RUN_AFCM Compute the AG-RaNN columns of Table 10, Example 1, Cases 6 and 7.
%   run_afcm([6 7],1000) runs the smallest system in each case.
%   The AFCM values are from Deng, He and Wang, Tables 2 and 4.
if nargin < 1, cases = [6 7]; end
if nargin < 2, totalWidths = 1000:1000:6000; end
validateattributes(cases, {'numeric'}, {'vector','nonempty','integer','>=',6,'<=',7});
validateattributes(totalWidths, {'numeric'}, {'vector','nonempty','integer','>',500,'<=',6000});
original = rng;
cleanup = onCleanup(@()rng(original));
[pt, wt] = agrann.gauss_legendre_2d(100,-1,1,-1,1);
results = table();
for caseNo = cases(:)'
    for M = totalWidths(:)'
        row = solve_case(caseNo,M,pt,wt);
        results = [results;row]; %#ok<AGROW>
        writetable(results,agrann.result_file('afcm','agrann.csv'));
        fprintf('Case %d: M=%d, initial=%.10g, final=%.10g\n', ...
            caseNo,M,row.L2_initial,row.L2_final)
    end
end
end

function row = solve_case(caseNo,M,pt,wt)
% Restart from the same initial fit for every budget. All 500 first-layer
% features are retained in these two cases, so the table reports M=m1+m2.
rng(1,'twister')
clockStart = tic;
m1 = 500;
m2 = M-m1;
eta = 1000;
if caseNo == 6
    ni = 600; nb = 5000; r2 = 30;
else
    ni = 300; nb = 3000; r2 = 10;
end
[g,dg,d2g] = agrann.wavelet_basis(0);
[pti,ptb] = agrann.uniform_points(2,-1,1,ni,nb);
n = size(pti,1);
W = unifrnd(-10,10,2,m1);
b = -sum(unifrnd(-1,1,2,m1).*W,1);
Ai = -sum(W.^2,1).*d2g(pti*W+b);
Ab = g(ptb*W+b);
Fi = forcing(pti,caseNo);
A = [Ai; eta*Ab];
F = [Fi; eta*solution(ptb,caseNo)];
a0 = agrann.solve_output_layer(A,F);
pruned = nnz(a0==0);
assert(pruned==0,'The first-layer rank differs from Table 10. Check the QR solver.');
exact = solution(pt,caseNo);
V1 = g(pt*W+b);
L2_initial = sqrt((wt'*(V1*a0-exact).^2)/(wt'*exact.^2));

lap = -(Ai*a0);
[~,I] = sort(abs(-lap-Fi));
I = I(end-m2+1:end);
centers = pti(I,:);
initialB = Ab*a0;
clear Ai Ab
H = unifrnd(-r2,r2,2,m2);
G = sqrt(sum(H.^2,1));
numRows = size(A,1);
if caseNo == 6
    V = (g(centers*W+b)*a0)';
    rowBlock = 40000;
    colBlock = 256;
    R = zeros(0,M+1);
else
    V0 = g(pti*W+b);
    V = (V0(I,:)*a0)';
    initial = V0*a0;
    clear V0
    rowBlock = numRows;
    colBlock = 128;
end

% Case 6: append row blocks of the augmented [A F] to the current
% triangular factor. Case 7: build a single dense least-squares system.
for first = 1:rowBlock:numRows
    rows = first:min(first+rowBlock-1,numRows);
    i = rows(rows <= n);
    ib = rows(rows > n)-n;
    if caseNo == 6
        offset = size(R,1);
        B = zeros(offset+numel(rows),M+1);
        B(1:offset,:) = R;
        B(offset+1:end,1:m1) = A(rows,:);
        B(offset+1:end,end) = F(rows);
    else
        offset = 0;
        B = A;
        clear A
        B(:,M) = 0;
    end
    if ~isempty(i)
        z = pti(i,:)*W+b;
        if caseNo == 6, initial = g(z)*a0; end
        D = dg(z);
        dx = (W(1,:).*D)*a0;
        dy = (W(2,:).*D)*a0;
        clear D z
    end
    for k = 1:colBlock:m2
        j = k:min(k+colBlock-1,m2);
        gx = H(1,j);
        gy = H(2,j);
        if ~isempty(i)
            tx = gx.*(pti(i,1)-centers(j,1)');
            ty = gy.*(pti(i,2)-centers(j,2)');
            wx = g(tx);
            wy = g(ty);
            t = initial*G(j)-V(j).*G(j);
            dt = dg(t).*G(j);
            B(offset+1:offset+numel(i),m1+j) = -wx.*wy.* ...
                (d2g(t).*G(j).^2.*(dx.^2+dy.^2) + dt.*lap(i)) - ...
                2*dt.*(gx.*dg(tx).*wy.*dx + wx.*gy.*dg(ty).*dy) - ...
                g(t).*(gx.^2.*d2g(tx).*wy + wx.*gy.^2.*d2g(ty));
        end
        if ~isempty(ib)
            B(offset+numel(i)+1:end,m1+j) = eta*(g(gx.*(ptb(ib,1)-centers(j,1)')).* ...
                g(gy.*(ptb(ib,2)-centers(j,2)')).*g(initialB(ib)*G(j)-V(j).*G(j)));
        end
    end
    clear tx ty wx wy t dt
    if caseNo == 6
        R = qr(B,'econ');
        clear B
    end
end
if caseNo == 6
    clear A
    % Use the original row count for the rank tolerance after compression.
    [Q,T,perm] = qr(R(:,1:M),'econ','vector');
    rankA = sum(abs(diag(T)) > numRows*eps*abs(T(1,1)));
    a = zeros(M,1);
    a(perm(1:rankA)) = T(1:rankA,1:rankA) \ (Q(:,1:rankA)'*R(:,end));
    clear R Q T
else
    a = agrann.solve_output_layer(B,F);
    clear B
end
V2 = g(H(1,:).*(pt(:,1)-centers(:,1)')).* ...
     g(H(2,:).*(pt(:,2)-centers(:,2)')).*g(V1*a0*G-V.*G);
y = V1*a(1:m1) + V2*a(m1+1:end);
L2_final = sqrt((wt'*(y-exact).^2)/(wt'*exact.^2));
assert(isfinite(L2_final),'Nonfinite Poisson error.');
elapsed_s = toc(clockStart);
row = table(caseNo,m1,m2,M,r2,numRows,pruned,L2_initial,L2_final,elapsed_s);
end

function u = solution(X,caseNo)
x = X(:,1);
y = X(:,2);
if caseNo == 6
    u = sum(exp(-1000*(x.^2 + (y-[2/3,-2/3]).^2)),2);
else
    u = exp(-1000*(x-y/20).^2);
end
end

function f = forcing(X,caseNo)
x = X(:,1);
y = X(:,2);
if caseNo == 6
    t = x.^2+(y-[2/3,-2/3]).^2;
    f = sum(4000*(1-1000*t).*exp(-1000*t),2);
else
    t = x-y/20;
    f = 2000*(1+1/20^2)*(1-2000*t.^2).*exp(-1000*t.^2);
end
end
