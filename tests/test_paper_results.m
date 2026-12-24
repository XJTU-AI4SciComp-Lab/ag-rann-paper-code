function count = test_paper_results(source,numbers)
%TEST_PAPER_RESULTS Check numerical error cells, at the precision in the paper.
% Default: recompute statistics from the archived records without training.
% test_paper_results('generated',[2 4]) checks fresh output only. Run
% reproduce_table for the selected tables first. Missing records fail.
if nargin<1, source='reference'; end
if nargin<2, numbers=[2 3 4 6 8 9 10 13 14 15 16 17]; end
source=validatestring(source,{'reference','generated'});
archived=strcmp(source,'reference');
base=fullfile(agrann.project_root(),'results');
ref=fullfile(base,'reference');
count=0;
for n=numbers(:)'
    [target,digits]=printed(n);
    switch n
        case 2
            t=data(2,'example1_poisson_case1/table02.csv');
            assert(isequal(t.m1',[200 300 350 400 450 500]));
            assert(isequal(t.r',[152 304 528 672 728 632]));
            x=t.relative_L2';
        case {3,15}
            if n==3
                v=matrix('ex1_Poisson__case2__case2.mat','example1_poisson_case2/case2.mat');
                widths=[1000 1500 2000]; batch=3; pruned=[0 8 47];
            else
                v=matrix('ex3_Burgers__case2__case2.mat','example3_burgers_case2/case2.mat');
                widths=500:500:2000; batch=4; pruned=[0 0 0 1];
            end
            assert(isequal(v(:,1)',repelem(widths,batch)));
            assert(isequal(v(:,3)',repelem(pruned,batch)));
            assert(isequal(v(:,4)',repmat(500*(1:batch),1,numel(widths))));
            x=[v(1:batch:end,2),reshape(v(:,5:end)',[],numel(widths))'];
            % Each starting approximation is shared across added widths.
            check(repelem(target(:,1),batch),v(:,2),digits,n);
        case {4,16}
            if n==4
                t=data(4,'poisson_sensitivity/per_seed.csv');
                modes=["gradient" "joint5" "joint10" "joint20"];
            else
                t=data(16,'burgers_sensitivity/per_seed.csv');
                modes=["gradient" "joint3p5" "joint7" "joint14"];
            end
            assert(height(t)==20);
            x=zeros(4,3);
            for k=1:4
                rows=t(t.mode==modes(k),:);
                seeds(rows,5);
                e=rows.e_final;
                x(k,:)=[median(e) min(e) max(e)];
            end
        case 6
            t=data(6,'example1_poisson_case3/table06.csv');
            assert(isequal(t.m1',[600 1000 1200 1400 1600 1800 2000]));
            assert(isequal([t.r1 t.r2],[11 14;42 27;19 54;61 32;24 73;77 37;43 70]));
            x=t.relative_L2';
        case 8
            v=matrix('ex1_Poisson__case4__case4.mat','example1_poisson_case4/case4.mat');
            assert(all(v(:,2)==0));
            x=v(:,[1 3:5]);
        case 9
            t=data(9,'peaks_seeds/peaks.csv');
            assert(height(t)==60);
            cases=["ring4" "ring16" "grid8"];
            x=zeros(3,7);
            for k=1:3
                rows=t(t.problem==cases(k),:);
                seeds(rows,20);
                x(k,:)=[mean(rows.initial) std(rows.initial) stats(rows.final)];
            end
        case 10
            t=sortrows(data(10,'afcm/agrann.csv'),{'caseNo','M'});
            assert(isequal(t.caseNo',repelem([6 7],6)) && all(t.pruned==0));
            assert(isequal(t.M',repmat(1000:1000:6000,1,2)) && all(t.m1+t.m2==t.M));
            x=reshape(t.L2_final,6,2)';
        case 13
            t=data(14,'burgers_seeds/seed01.csv');
            t=sortrows(t(t.seed==1,:),'width');
            assert(isequal([t.rt t.rx],[1 1;3 11;3 30;12 40;16 33]));
            x=t.relativeL2';
        case 14
            t=data(14,'burgers_seeds/stages.csv');
            assert(height(t)==100);
            x=zeros(5,5);
            for k=1:5
                rows=t(t.width==k*200,:);
                seeds(rows,20);
                x(k,:)=stats(rows.relativeL2);
            end
        case 17
            t=data(17,'burgers_case4/growth.csv');
            assert(isequal(t.width',[100 200 300]) && isequal([t.r1 t.r2],[1 1;3 8;3 8]));
            assert(t.changeL1(2)>=0.05 && t.changeL1(3)<0.05);
            x=[t.relativeL2' t.changeL1(2:3)'];
    end
    check(target,x,digits,n);
    count=count+numel(target);
    fprintf('Table %d: %d entries agree.\n',n,numel(target));
end
fprintf('%d %s entries match the printed precision.\n',count,source);

    function t=data(index,generated)
        if archived
            file=fullfile(ref,sprintf('table%02d.csv',index));
        else
            file=fullfile(base,generated);
        end
        t=readtable(file,'TextType','string');
    end

    function v=matrix(archive,generated)
        if archived, file=fullfile(ref,archive); else, file=fullfile(base,generated); end
        a=load(file,'result');
        v=a.result;
    end
end

function seeds(t,n)
assert(isequal(sort(t.seed),(1:n)'),'Incorrect set of seeds.');
end

function s=stats(v)
s=[mean(v),std(v),min(v),median(v),max(v)];
end

function check(expected,observed,digits,n)
assert(isequal(size(expected),size(observed)),'Wrong shape in Table %d.',n);
% Tolerance is half one unit in the last reported significant digit.
tol=0.5*10.^(floor(log10(abs(expected)))-digits+1);
bad=find(~isfinite(observed) | abs(expected-observed)>tol,1);
if ~isempty(bad)
    [i,j]=ind2sub(size(expected),bad);
    error('Table %d, numeric block (%d,%d): paper %.10g, observed %.15g.', ...
        n,i,j,expected(bad),observed(bad));
end
end

function [t,digits]=printed(n)
% Numeric targets from the manuscript. Exclude times and cited AFCM data.
digits=3;
switch n
    case 2
        t=[2.68e-04 6.41e-08 2.85e-08 4.37e-09 5.89e-09 3.45e-11];
    case 3
        t=[1.49e-02 1.48e-03 1.69e-03 3.21e-04 8.03e-05 1.48e-03 1.55e-04 9.66e-05 2.00e-05 1.48e-03 4.00e-05 4.09e-05 7.84e-06;
           8.39e-03 6.67e-04 1.48e-03 1.83e-04 2.86e-05 6.65e-04 7.77e-05 4.76e-05 5.90e-06 6.63e-04 1.73e-05 1.68e-05 1.99e-06;
           5.59e-03 4.37e-04 9.91e-04 1.25e-04 1.49e-05 4.38e-04 5.28e-05 3.13e-05 2.33e-06 4.36e-04 1.10e-05 1.37e-05 8.77e-07];
    case 4
        t=[9.66e-05 9.53e-05 1.02e-04;
           3.62e-05 3.51e-05 3.96e-05;
           2.07e-05 2.00e-05 2.55e-05;
           6.91e-05 6.34e-05 7.37e-05];
    case 6
        t=[3.12e-02 1.66e-02 1.27e-02 1.06e-02 8.87e-03 7.28e-03 6.37e-03];
    case 8
        t=[2.07e-01 1.74e-02 1.11e-02 6.75e-03;
           1.40e-01 8.07e-03 4.10e-03 2.49e-03;
           1.01e-01 3.18e-03 1.67e-03 8.33e-04];
    case 9
        digits=4;
        t=[7.727e-01 1.331e-02 2.987e-04 9.097e-05 1.613e-04 3.013e-04 4.985e-04;
           7.689e-01 1.285e-02 3.480e-03 1.020e-03 1.727e-03 3.734e-03 5.388e-03;
           7.291e-01 4.332e-02 4.658e-02 1.110e-02 3.209e-02 4.703e-02 6.885e-02];
    case 10
        t=[6.38e-05 3.56e-06 6.58e-07 1.74e-07 9.47e-08 4.89e-08;
           4.29e-03 1.37e-04 3.40e-05 1.68e-05 1.13e-05 9.02e-06];
    case 13
        t=[1.64e-01 1.03e-02 5.47e-04 1.52e-04 2.83e-05];
    case 14
        digits=4;
        t=[1.635e-01 2.739e-04 1.630e-01 1.635e-01 1.643e-01;
           8.964e-03 1.691e-03 5.998e-03 9.168e-03 1.203e-02;
           4.843e-04 1.540e-04 3.461e-04 4.418e-04 9.417e-04;
           1.096e-04 3.386e-05 7.630e-05 9.608e-05 2.103e-04;
           3.432e-05 1.109e-05 1.992e-05 3.282e-05 6.363e-05];
    case 15
        digits=5;
        t=[4.6751e-02 9.7075e-04 1.4573e-05 6.4466e-04 2.3714e-06 8.6776e-04 1.1056e-06 8.9529e-04 7.5869e-07;
           3.7728e-02 2.1327e-04 6.4042e-07 1.3562e-04 1.6248e-07 8.8369e-05 9.0792e-08 1.1498e-04 6.6193e-08;
           3.9069e-02 1.8079e-04 7.5888e-08 1.3569e-04 1.9473e-08 1.2961e-04 1.3270e-08 1.3633e-04 8.5712e-09;
           3.9792e-02 6.1095e-05 4.8932e-08 4.2073e-05 1.3775e-08 6.1527e-05 8.8432e-09 7.2543e-05 6.0854e-09];
    case 16
        t=[3.60e-05 5.51e-06 7.25e-05;
           2.98e-08 1.70e-08 3.48e-08;
           4.83e-09 2.82e-09 6.09e-09;
           2.60e-09 1.68e-09 3.70e-09];
    case 17
        digits=5;
        t=[1.8372e-01 1.3625e-01 1.2972e-01 9.0316e-02 2.8132e-02];
    otherwise
        error('No local error table with number %d.',n);
end
end
