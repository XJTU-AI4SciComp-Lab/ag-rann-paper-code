function run_poly_seeds(seeds, blocksize)
%RUN_POLY_SEEDS Solve Example 2 for the five orders in Figure 15.
%   The full sweep uses seeds 1:20 and a block size of 3000. Interrupted runs
%   resume from results/polyharmonic/P*.mat. To start over, move those files
%   to a different directory. Run validate_poly_seeds after a complete sweep.
if nargin < 1, seeds = 1:20; end
if nargin < 2, blocksize = 3000; end
validateattributes(seeds, {'numeric'}, {'integer','>=',1,'<=',20,'vector'});
validateattributes(blocksize, {'numeric'}, {'scalar','integer','positive'});
previousRng = rng;
cleanup = onCleanup(@() rng(previousRng)); %#ok<NASGU>
quadfile = agrann.result_file('polyharmonic','quadrature.mat');
out = fileparts(quadfile);
ref = paper_frequencies();
if ~isfile(quadfile)
    [xy,w] = agrann.gauss_legendre_2d(240,-1,1,-1,1);
    exact = sin(pi*xy(:,1)).*sin(20*pi*xy(:,2));
    save(quadfile,'xy','w','exact');
end
load(quadfile,'xy','w','exact');
assert(isequal(size(xy),[57600,2]) && all(w>0) && abs(sum(w)-4)<1e-10);
norm2 = w'*(exact.^2);
state = cell(height(ref),1);
for j=1:height(ref)
    p = ref.P(j);
    file = fullfile(out,sprintf('P%d.mat',p));
    if isfile(file)
        saved = load(file);
        assert(saved.P==p && isequal(size(saved.data),[20,8]) && ...
            isequal(size(saved.errors),[numel(w),20]), ...
            'Unexpected checkpoint layout in %s.',file);
        done = isfinite(saved.data(:,6));
        assert(all(saved.data(done,8)==blocksize), ...
            'Block size differs from the existing checkpoint in %s.',file);
        state{j}=saved;
    else
        state{j}=struct('P',p,'errors',nan(numel(w),20),'data',nan(20,8));
    end
end
for seed=seeds(:)'
    for j=1:height(ref)
        s=state{j};
        if isfinite(s.data(seed,6)), continue; end
        p=s.P;
        fprintf('Solving P=%d, rng(%d)\n',p,seed);
        [r,diff]=HighOrderHard(0.5,10,p,seed,xy,w,blocksize);
        assert(isequal(r.r,[ref.r_x(j),ref.r_y(j)]) && ...
            r.candidate_fft_count==ref.candidate_fft_count(j));
        assert(isfinite(r.relative_L2_error) && all(isfinite(diff)));
        assert(abs(sqrt(w'*(diff.^2)/norm2)/r.relative_L2_error-1)<1e-11);
        s.errors(:,seed)=diff;
        s.data(seed,:)=[p,seed,r.r,r.candidate_fft_count, ...
            r.relative_L2_error,r.elapsed_time,blocksize];
        file=fullfile(out,sprintf('P%d.mat',p));
        save(file,'-struct','s','-v6');
        state{j}=s;
        write_outputs(out,state,w,norm2);
    end
end
% Repair any missing summary files when resuming a completed calculation.
write_outputs(out,state,w,norm2);
end

function write_outputs(out,state,w,norm2)
rows=zeros(0,8);
summaries=zeros(0,11);
for j=1:numel(state)
    s=state{j};
    ok=isfinite(s.data(:,6));
    if ~any(ok), continue; end
    v=s.data(ok,6);
    meanerr=mean(s.errors(:,ok),2);
    ensemble=sqrt(w'*(meanerr.^2)/norm2);
    rows=[rows;s.data(ok,:)]; %#ok<AGROW>
    summaries(end+1,:)=[s.P,numel(v),s.data(1,6),mean(v),std(v), ...
        min(v),median(v),max(v),ensemble,mean(s.data(ok,7)),max(v)/min(v)]; %#ok<AGROW>
end
writetable(array2table(rows,'VariableNames',{'P','seed','r_x','r_y',...
    'N_FFT','relative_L2_error','seconds','blocksize'}),fullfile(out,'seeds.csv'));
writetable(array2table(summaries,'VariableNames',{'P','count','seed1',...
    'mean','std','min','median','max','ensemble','mean_seconds','max_over_min'}),...
    fullfile(out,'summary.csv'));
end
