function [values,plotData] = burgers_layer_fit(seed,m1,m2,ranges,paired)
%BURGERS_LAYER_FIT Example 4 Case 2, common solver for Tables 15 and 16.
% Each row [initial error, final error, number of replaced columns]
% corresponds to one scale in ranges. NaN selects the gradient rule.
% For the sensitivity study, all random branches use a common matrix Z.
% Figure 19 also needs the intermediate errors and the two predictions.
record = nargout > 1;
if record, assert(isscalar(ranges),'Request plot data for one fit at a time.'); end
state=rng;
restoreRng=onCleanup(@()rng(state)); %#ok<NASGU>
oldwarnings=warning;
restoreWarnings=onCleanup(@()warning(oldwarnings)); %#ok<NASGU>
warning('off','MATLAB:rankDeficientMatrix');
warning('off','MATLAB:nearlySingularMatrix');
[pt,wt]=agrann.gauss_legendre_2d(100,0,1,0,1);
exact=agrann.problems.burgers_logistic_solution(pt,0.01);

p=prepare(seed,m1,m2,pt,wt,exact,record);
test=tanh(pt*p.W+p.b);
val=test*p.a0;
initial=relerr(val,exact,wt);
values=zeros(numel(ranges),3);
if paired
    Z=unifrnd(-1,1,2,m2);
end
for j=1:numel(ranges)
    r=ranges(j);
    if isnan(r)
        h=p.grad;
    elseif paired
        h=r*Z;
    else
        h=unifrnd(-r,r,2,m2);
    end
    q=sqrt(sum(h.^2,1));
    phi=exp(-(h(1,:).*(pt(:,1)-p.centers(:,1)')).^2/2).* ...
        exp(-(h(2,:).*(pt(:,2)-p.centers(:,2)')).^2/2).*exp(-(val*q-p.V.*q).^2/2);
    [coeff,errors]=newton(p,h,q,test,phi,wt,exact,record);
    y=test(:,p.idx)*coeff(p.idx)+phi*coeff(p.idx2);
    e=relerr(y,exact,wt);
    assert(isfinite(e),'Nonfinite error at seed %d.',seed);
    values(j,:)=[initial,e,nnz(p.a0==0)];
    fprintf('Seed %d m1=%d m2=%d r=%g (NaN: gradient), initial=%.12g final=%.12g\n', ...
        seed,m1,m2,r,initial,e)
    if record
        plotData=struct('points',pt,'exact',exact,'initial',val,'final',y, ...
            'errors',[p.history,errors]);
    end
end
end

function p=prepare(seed,m,m2,pt,wt,exact,record)
% Mirror Burgers1D.m. Select centres with the absolute residual in the
% tenth linearized Picard system. Use the original column replacement order.
rng(seed); eta=100; E=.01; n=200;
W=unifrnd(-20,20,2,m);
b=-sum([unifrnd(0,1,1,m);unifrnd(0,1,1,m)].*W,1);
line=linspace(1e-10,1-1e-10,n);
[P,Q]=meshgrid(line,line);
pi=[P(:),Q(:)];
edge=linspace(0,1,n)';
pb=[edge,zeros(n,1);edge,ones(n,1);zeros(n,1),edge];
Ab=tanh(pb*W+b); Fb=agrann.problems.burgers_logistic_solution(pb,E);
v=tanh(pi*W+b);
d=1-v.^2;
dt=W(1,:).*d; dx=W(2,:).*d; dxx=W(2,:).^2.*(-2*v.*d);
clear d
Fi=agrann.problems.zero_forcing(pi);
a0=zeros(m,1);
history=zeros(1,10);
if record, test=tanh(pt*W+b); end
for i=1:10
    Ai=dt+v*a0.*dx-E*dxx;
    A=[Ai;eta*Ab]; F=[Fi;eta*Fb];
    a0=agrann.solve_output_layer(A,F);
    if record, history(i)=relerr(test*a0,exact,wt); end
    clear Ai
    if i<10, clear A; end
end
cut=find(a0==0);
assert(m2>=numel(cut),'More zero coefficients than available second-layer features.');
idx2=[cut;(m+1:m+m2-length(cut))'];
idx=find(a0~=0);
[~,I]=sort(abs(A(1:n*n,:)*a0-F(1:n*n))); I=I(end-m2+1:end);
clear A
centers=pi(I,:);
D=1-tanh(centers*W+b).^2;
grad=.1*[(repmat(W(1,:),m2,1).*D)*a0 (repmat(W(2,:),m2,1).*D)*a0]';
V=(tanh(centers*W+b)*a0)';
p=struct('a0',a0,'W',W,'b',b,'idx',idx,'idx2',idx2,'centers',centers,'history',history,'grad',grad,'V',V,...
    'pi',pi,'pb',pb,'eta',eta,'E',E,'Fb',Fb,'Fi',Fi,'Ab',Ab(:,idx),'ui',v*a0,'ub',Ab*a0,'ut',dt*a0,'ux',dx*a0,'uxx',dxx*a0);
p.v=v(:,idx); clear v
p.dt=dt(:,idx); clear dt
p.dx=dx(:,idx); clear dx
p.dxx=dxx(:,idx); clear dxx
end

function [coeff,errors]=newton(p,h,q,test,testPhi,wt,exact,record)
% Assemble derivative arrays in chunks, then solve one full dense QR per
% Newton step. Keep the two terms of the spatial derivative separate in Unx.
[a,d1,d2]=agrann.wavelet_basis(0);
n=size(p.pi,1); nB=size(p.pb,1); m=size(h,2);
idx=p.idx; idx2=p.idx2; ncol=length(idx)+m;
A=zeros(n+nB,ncol);
A(n+1:end,idx)=p.eta*p.Ab;
B=a(h(1,:).*(p.pb(:,1)-p.centers(:,1)')).*a(h(2,:).*(p.pb(:,2)-p.centers(:,2)')).*a(p.ub*q-p.V.*q);
A(n+1:end,idx2)=p.eta*B;
phi=zeros(n,m); pt=zeros(n,m); px1=zeros(n,m); px2=zeros(n,m); pxx=zeros(n,m);
for start=1:2000:n
    k=start:min(start+1999,n);
    tt=h(1,:).*(p.pi(k,1)-p.centers(:,1)');
    xx=h(2,:).*(p.pi(k,2)-p.centers(:,2)');
    T=a(tt); X=a(xx); T1=h(1,:).*d1(tt); X1=h(2,:).*d1(xx); X2=h(2,:).^2.*d2(xx);
    z=p.ui(k)*q-p.V.*q;
    U=a(z); du=d1(z).*q;
    Ut=du.*p.ut(k); Ux=du.*p.ux(k);
    Uxx=d2(z).*q.^2.*p.ux(k).^2 + du.*p.uxx(k);
    phi(k,:)=T.*X.*U;
    pt(k,:)=T1.*X.*U + T.*X.*Ut;
    px1(k,:)=T.*X1.*U;
    px2(k,:)=T.*X.*Ux;
    pxx(k,:)=T.*X.*Uxx + 2*T.*X1.*Ux + T.*X2.*U;
end
clear tt xx T X T1 X1 X2 z U du Ut Ux Uxx
coeff=[p.a0;zeros(ncol-numel(p.a0),1)];
errors=zeros(1,3);
for i=1:3
    Un=p.v*coeff(idx) + phi*coeff(idx2);
    Unx=p.dx*coeff(idx) + px1*coeff(idx2) + px2*coeff(idx2);
    for start=1:5000:n
        k=start:min(start+4999,n);
        A(k,idx)=p.dt(k,:) + Un(k).*p.dx(k,:) + p.v(k,:).*Unx(k) - p.E*p.dxx(k,:);
        A(k,idx2)=pt(k,:) + Un(k).*(px1(k,:)+px2(k,:)) + phi(k,:).*Unx(k) - p.E*pxx(k,:);
    end
    F=[p.Fi+Un.*Unx;p.eta*p.Fb];
    coeff=agrann.solve_output_layer(A,F,0,1);
    if record
        errors(i)=relerr(test(:,idx)*coeff(idx)+testPhi*coeff(idx2),exact,wt);
    end
end
end

function e=relerr(y,u0,wt)
e=sqrt((wt'*(y-u0).^2)/(wt'*u0.^2));
end
