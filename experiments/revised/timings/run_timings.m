function [summary, stages] = run_timings(whichCase, repeats, outputDir)
%RUN_TIMINGS Recompute the mean wall times in Tables 7 and 18 with rng(1).
%   run_timings('poisson'), run_timings('burgers'), or run_timings('both')
%   run_timings('both',3) records each trial and arithmetic means.
%   The optional third argument overrides results/timings.
%   Elapsed times depend on hardware and load. RelativeL2 in the detailed
%   logs is a 100-by-100 diagnostic evaluated after timing. For the final
%   shock error, use the separate segmented quadrature in Example 4 Case 4.
if nargin < 1, whichCase = 'both'; end
if nargin < 2, repeats = 3; end
validateattributes(repeats,{'numeric'},{'scalar','real','integer','positive','finite'});
if nargin < 3, outputDir = fullfile(agrann.project_root(),'results','timings'); end
outputDir = char(outputDir);
if ~isfolder(outputDir), mkdir(outputDir); end
whichCase = validatestring(whichCase, {'both','poisson','burgers'});
names = ["poisson","burgers"];
if ~strcmp(whichCase,'both'), names = string(whichCase); end
% Save the state by value before the first case. Suppress routine numerical
% warnings as the source drivers, restoring the caller's state on every exit.
originalRNG = rng;
restoreRNG = onCleanup(@() rng(originalRNG)); %#ok<NASGU>
originalWarnings = warning;
restoreWarnings = onCleanup(@() warning(originalWarnings)); %#ok<NASGU>
warning('off','MATLAB:rankDeficientMatrix');
warning('off','MATLAB:nearlySingularMatrix');
summary = table();
stages = table();
for name = names
    prefix = fullfile(outputDir, char(name));
    for trial = 1:repeats
        fprintf('Starting %s timing %d/%d (seed 1)\n', name, trial, repeats);
        if name == "poisson"
            [rec, meta] = poissonCase();
            paperFile = 'table_07.csv';
        else
            [rec, meta] = burgersCase();
            paperFile = 'table_18.csv';
        end
        [totals, detail] = makeTables(name,rec);
        totals.Trial = trial;
        detail.Trial = repmat(trial,height(detail),1);
        meta.matlab = version;
        meta.computer = computer;
        meta.seed = 1;
        meta.recorded = datetime('now');
        check = table(name,trial,meta.pruned,meta.interior,meta.boundary, ...
            'VariableNames',{'Problem','Trial','Pruned','Interior','Boundary'});
        if name == "burgers"
            check.QuadratureSetup_s = meta.quadratureSetup_s;
            check.ExtraDiscontinuous_s = meta.extraDiscontinuous_s;
            check.StopReached = meta.stopReached;
            check.Threshold = meta.threshold;
            check.ShockSpeed = meta.shockSpeed;
            check.RHpoints = meta.RHpoints;
        end
        if trial == 1
            trials = totals;
            steps = detail;
            diagnostics = check;
        else
            trials = [trials; totals]; %#ok<AGROW>
            steps = [steps; detail]; %#ok<AGROW>
            diagnostics = [diagnostics; check]; %#ok<AGROW>
        end
        save(sprintf('%s_trial%02d.mat',prefix,trial),'totals','detail','meta');
        writetable(trials,[prefix '_summary.csv']);
        writetable(steps,[prefix '_stages.csv']);
        writetable(diagnostics,[prefix '_checks.csv']);
        disp(totals)
    end
    % Compare runs by stage name. Never silently align different split paths.
    for t = 2:repeats
        assert(isequal(steps.Stage(steps.Trial==1), steps.Stage(steps.Trial==t)), ...
            'Different growth schedules occurred. Inspect the individual trials.');
    end
    totalMean = meanTrials(trials,repeats);
    stageMeans = meanTrials(steps,repeats);
    writetable(totalMean,[prefix '_mean.csv']);
    writetable(stageMeans,[prefix '_stage_means.csv']);
    report = summarize_timings(stageMeans);
    writetable(report,fullfile(outputDir,paperFile));
    disp(report)
    if isempty(summary)
        summary = trials;
        stages = steps;
    else
        summary = [summary; trials]; %#ok<AGROW>
        stages = [stages; steps]; %#ok<AGROW>
    end
end
end

function out = meanTrials(rows,repeats)
out = rows(rows.Trial==1,:);
out.Trial = [];
for j = 1:width(out)
    key = out.Properties.VariableNames{j};
    if isnumeric(out.(key))
        out.(key) = mean(reshape(rows.(key),height(out),repeats),2);
    end
end
out.Trials = repmat(repeats,height(out),1);
end

function rec = allocate(n)
rec.stage = strings(n,1);
rec.cost = zeros(n,6);  % frequency, neuron, layer, split, assembly, least squares
rec.elapsed = zeros(n,1);
rec.calls = zeros(n,1);
rec.picard = zeros(n,1);
rec.newton = zeros(n,1);
rec.rows = zeros(n,1);
rec.dof = zeros(n,1);
rec.range = nan(n,2);
rec.stop = nan(n,1);
rec.error = nan(n,1);
end

function [summary, stages] = makeTables(name,rec)
n = find(rec.elapsed>0,1,'last');
idx = (1:n)';
durations = diff([0; rec.elapsed(idx)]);
cost = rec.cost(idx,:);
% Time not covered by the six disjoint inner timers is chiefly setup,
% including generation of collocation points and stopping-rule quadrature.
other = durations - sum(cost,2);
assert(all(other >= -1e-6) && all(isfinite(rec.error(idx))), ...
    'Timing overlap or a non-finite relative error was detected.');
columns = {'Frequency_s','Neuron_s','Layer_s','Split_s','Assembly_s', ...
    'LeastSquares_s','Other_s','Total_s'};
stages = [table(repmat(name,n,1), rec.stage(idx), ...
    'VariableNames',{'Problem','Stage'}), ...
    array2table([cost other durations],'VariableNames',columns), ...
    table(rec.calls(idx),rec.picard(idx),rec.newton(idx),rec.rows(idx), ...
    rec.dof(idx),rec.range(idx,1),rec.range(idx,2),rec.stop(idx),rec.error(idx), ...
    'VariableNames',{'LSCalls','Picard','Newton','Rows','DoF','R1','R2', ...
    'IntegralChange','RelativeL2'})];
total = rec.elapsed(n);
components = sum([cost other],1);
assert(abs(sum(components)-total) < 1e-8*max(1,total));
assert(all(rec.calls(idx) > 0));
if name == "burgers"
    assert(all(rec.calls(idx) == rec.picard(idx)+rec.newton(idx)));
else
    assert(all(rec.calls(idx)==1));
end
summary = [table(name,1,'VariableNames',{'Problem','Seed'}), ...
    array2table([components total],'VariableNames',columns), ...
    table(sum(rec.calls),sum(rec.picard),sum(rec.newton),rec.error(n), ...
    'VariableNames',{'LSCalls','Picard','Newton','RelativeL2'})];
end

function [rec, meta] = poissonCase()
% experiments/example1_poisson/case3/Poisson2D_case3.m. Keep the original spectral index
% arithmetic, candidate bank, growth schedule and joint least-squares solves.
rec = allocate(8);
coefficients = cell(7,1);
wall = tic;
num_inter = 300;
num_bound = 3000;
num_neuron = 200 * [3 2 1 1 1 1 1];
num_neuron_add = 1500;
r_neuron_range = 100;
penalty_bound_init = 3000;
S = 120;
pre_weight = 100;
scale1 = 1;
scale2 = 1;
grad_random = 10;
rng(1);

Fs = 100;

solu = @(x)agrann.problems.poisson_sharp_solution(x, S);
rhs = @(x)agrann.problems.poisson_sharp_forcing(x, S);
left = 0;
right = 1;
ni = num_inter;
nb = num_bound;
m = num_neuron;
m_add = num_neuron_add;
r = r_neuron_range;
eta0 = penalty_bound_init;
pw = pre_weight;
[atv0, diff1_atv0, diff2_atv0] = agrann.wavelet_basis(0);
[atv1, diff1_atv1, diff2_atv1] = agrann.wavelet_basis(0);
[atv2, diff1_atv2, diff2_atv2] = agrann.wavelet_basis(0);
[pti, ptb] = agrann.uniform_points(2, left, right, ni, nb);
ni = size(pti, 1);

part = tic;
T = 1 / Fs;
[tx, ty] = meshgrid(left : T : right);
L = length(left : T : right);

P_rhs = abs(fft2(reshape(rhs([tx(:) ty(:)]), L, L)));
P_rhs = P_rhs(1 : (L + 1) / 2, 1 : (L + 1) / 2);

Wf = linspace(0, r, pw + 1);
Wf = Wf(2 : end);
[Wf1, Wf2] = meshgrid(Wf);
Wf = [Wf1(:)'; Wf2(:)'];
D2X = - sum(Wf .^ 2, 1) .* diff2_atv1([tx(:) - (left + right) / 2, ty(:) - (left + right) / 2] * Wf);
P_weight = abs(fft2(reshape(D2X, L, L, pw ^ 2)));
P_weight = P_weight(1 : ((L + 1) / 2), 1 : ((L + 1) / 2), :);

[~, maxrhs] = max(P_rhs, [], "all");
[~, maxPwt] = max(P_weight, [], [1, 2], 'linear');
maxPwt = reshape(maxPwt, 1, pw ^ 2) - (0 : pw ^ 2 - 1) * ((L + 1) / 2) ^ 2;
maxPwt = [maxPwt - floor(maxPwt / ((L + 1) / 2)) * ((L + 1) / 2); floor(maxPwt / ((L + 1) / 2)) + 1];
maxrhs = [maxrhs - floor(maxrhs / ((L + 1) / 2)) * ((L + 1) / 2); floor(maxrhs / ((L + 1) / 2)) + 1];
I = find(maxPwt(1, :) > maxrhs(1) & maxPwt(2, :) > maxrhs(2));
[~, r] = min(sum(maxPwt(:, I) .^ 2, 1));
r = Wf(:, I(r));
clear D2X P_weight
W = [unifrnd(-r(1), r(1), 1, m(1)); unifrnd(-r(2), r(2), 1, m(1))];
b = unifrnd(left, right, 2, m(1));
b = - sum(b .* W, 1);
rec.cost(1,1) = toc(part);
rec.stage(1) = "initial";
rec.range(1,:) = r(:).';

part = tic;
Ai = - sum(W .^ 2, 1) .* diff2_atv1(pti * W + b);
Fi = rhs(pti);

Ab = atv1(ptb * W + b);
Fb = solu(ptb);

A = [Ai; eta0 * Ab];
F = [Fi; eta0 * Fb];
rec.cost(1,5) = toc(part);
part = tic;
Ur = agrann.solve_output_layer(A, F);
rec.cost(1,6) = toc(part);
rec.calls(1) = 1;
[rec.rows(1),rec.dof(1)] = size(A);
coefficients{1} = Ur;
rec.elapsed(1) = toc(wall);

for i = 2 : length(m)
    % The current spectrum drives the *next* width choice. No unused FFT
    % is needed after the final iteration.
    part = tic;
    X_lhs = reshape(- sum(W .^ 2, 1) .* diff2_atv1([tx(:) ty(:)] * W + b) * Ur, L, L);
    Y_lhs = fft2(X_lhs);
    P_lhs = abs(Y_lhs);
    P_lhs = P_lhs(1 : (L + 1) / 2, 1 : (L + 1) / 2);
    [~, maxrhs] = max(abs(P_lhs - P_rhs), [], "all");
    maxrhs = [maxrhs - floor(maxrhs / ((L + 1) / 2)) * ((L + 1) / 2); floor(maxrhs / ((L + 1) / 2)) + 1];
    I = [find(maxPwt(1, :) > maxrhs(1) & maxPwt(2, :) > maxrhs(2)) pw ^ 2];
    [~, r] = min(sum(maxPwt(:, I) .^ 2, 1));
    r = Wf(:, I(r));
    W_add = [unifrnd(-r(1), r(1), 1, m(i)); unifrnd(-r(2), r(2), 1, m(i))];
    b_add = unifrnd(left, right, 2, m(i));
    b_add = - sum(b_add .* W_add, 1);
    W = [W, W_add];
    b = [b, b_add];
    rec.cost(i,2) = toc(part);
    rec.stage(i) = "width_" + string(i-1);
    rec.range(i,:) = r(:).';

    part = tic;
    Ai = [Ai, - sum(W_add .^ 2, 1) .* diff2_atv1(pti * W_add + b_add)];

    Ab = [Ab, atv1(ptb * W_add + b_add)];

    A = [Ai; eta0 * Ab];
    F = [Fi; eta0 * Fb];
    rec.cost(i,5) = toc(part);
    part = tic;
    Ur = agrann.solve_output_layer(A, F);
    rec.cost(i,6) = toc(part);
    rec.calls(i) = 1;
    [rec.rows(i),rec.dof(i)] = size(A);
    coefficients{i} = Ur;
    rec.elapsed(i) = toc(wall);
end

k = length(m)+1;
clear A
rec.stage(k) = "layer_gaussian";
rec.range(k,:) = [grad_random,grad_random];
part = tic;
I2 = find(Ur == 0);
m2 = size(I2, 1);
pruned = m2;
m = sum(m);
if m2 < m_add
    I2 = [I2; (m + 1 : m + m_add - m2)'];
    m = m + m_add - m2;
    m2 = m_add;
end

I1 = (1 : m)';
I1(ismember(I1, I2)) = [];

[~, I] = sort(abs(Ai(1 : ni, :) * Ur - Fi(1 : ni)));
I = I(end - m2 + 1:end);
grad = unifrnd(-grad_random, grad_random, 2, m2);
V_atv1 = atv1(pti * W + b);
G = scale1 * sqrt(sum(grad .^ 2, 1));
V = (V_atv1(I, :) * Ur)';

grad = scale2 * grad;
rec.cost(k,3) = toc(part);

part = tic;
% Contract each full derivative matrix with Ur once and release it.
% This preserves the source's matrix-vector products at lower peak memory.
baseValues = V_atv1 * Ur;
clear V_atv1
baseLaplace = (sum(W .^ 2, 1) .* diff2_atv1(pti * W + b)) * Ur;
V_diff1_atv1_0 = diff1_atv1(pti * W + b);
baseDx = (W(1, :) .* V_diff1_atv1_0) * Ur;
baseDy = (W(2, :) .* V_diff1_atv1_0) * Ur;
clear V_diff1_atv1_0

% Use the same column blocks as the numerical driver. Avoid allocating
% multiple 90000-by-1500 arrays while evaluating the layer Laplacian.
baseBoundary = Ab * Ur;
A = [Ai; eta0 * Ab];
F = [Fi; eta0 * Fb];
clear Ai Ab
A = agrann.poisson_layer_system(A,pti,ptb,eta0,pti(I,:),I2,grad,G,V, ...
    baseValues,baseBoundary,baseDx,baseDy,baseLaplace,true);
Ur_old = Ur;
rec.cost(k,5) = toc(part);
part = tic;
Ur = agrann.solve_output_layer(A, F);
rec.cost(k,6) = toc(part);
rec.calls(k) = 1;
[rec.rows(k),rec.dof(k)] = size(A);
rec.elapsed(k) = toc(wall);

% Validation only, strictly after the last timed event.
clear A
[err_pt, err_wt] = agrann.gauss_legendre_2d(100, left, right, left, right);
U_err = solu(err_pt);
for j = 1:k-1
    cols = 1:numel(coefficients{j});
    err = atv1(err_pt * W(:,cols) + b(:,cols)) * coefficients{j} - U_err;
    rec.error(j) = sqrt((err_wt' * err.^2)/(err_wt' * U_err.^2));
end
V_err1 = atv1(err_pt * W + b);
V_err2 = atv2(V_err1 * Ur_old * G - V .* G);
err_point = V_err1(:, I1) * Ur(I1) + atv0(grad(1, :) .* (err_pt(:, 1) - pti(I, 1)')) .* atv0(grad(2, :) .* (err_pt(:, 2) - pti(I, 2)')) .* V_err2 * Ur(I2) - U_err;
err_L2_rel = sqrt(err_wt' * err_point .^ 2 / (err_wt' * U_err .^ 2));
rec.error(k) = err_L2_rel;
meta.source = 'experiments/example1_poisson/case3/Poisson2D_case3.m';
meta.interior = size(pti,1);
meta.boundary = size(ptb,1);
meta.penalty = eta0;
meta.candidates = pw^2;
meta.pruned = pruned;
meta.widthSchedule = num_neuron;
meta.newLayer = m2;
end

function [rec, meta] = burgersCase()
% experiments/example3_burgers/case4/Burgers1D_case4_ALL.m. The two layer activations
% share their centers. Only the Gaussian fit determines the threshold,
% the point classifications and the estimated shock interface.
rec = allocate(7);
predictions = cell(7,1);
wall = tic;
num_inter = 300;
num_bound = 400;
num_neuron = 100 * ones(1, 4);
stopTolerance = 0.05;
num_neuron_add = 700;
r_neuron_range = 100;
r_init = [1, 1];
penalty_bound_init = 20;
pre_weight = 100;
scale2 = 1;
grad_random = 10;
max_it = [10, 0, 5, 0, 0, 5, 2, 0];
rng(1);

Fs = 100;
solu = @(x)agrann.problems.burgers_step_solution(x);

left = 0;
right = 1;
bottom = -1;
top = 2;
ni = num_inter;
nb = num_bound;
m = num_neuron;
m_add = num_neuron_add;
r = r_neuron_range;
eta0 = penalty_bound_init;
pw = pre_weight;
atv1 = @(x) exp(-x .^ 2 ./ 2);
diff1_atv1 = @(x) - x .* exp(- x .^ 2 / 2);

[atv0, diff1_atv0, ~] = agrann.wavelet_basis(0);
[atv21, diff1_atv21, ~] = agrann.wavelet_basis(0);

atv22 = @(x) (sign(x) + 1) / 2 .* x + (sign(x) + 1) / 2;
diff1_atv22 = @(x) (sign(x) + 1) / 2;

% Use only the Gaussian fit for the splitting decision.
atv2 = atv21;

% The 100^2 rule is part of the stopping decision. Only the evaluation of
% the exact field for diagnostics is outside both timed intervals.
quadrature = tic;
err_n = 100;
[err_pt, err_wt] = agrann.gauss_legendre_2d(err_n, left, right, bottom, top);
quadratureSeconds = toc(quadrature);
setup = toc(wall);
U_err = solu(err_pt);
wall = tic;
eps = 1e-10;
ptt1 = linspace(left + eps, right - eps, (right - left) / (top - bottom) * ni);
ptt2 = linspace(bottom + eps, top - eps, ni);
[pttx, ptty] = meshgrid(ptt1, ptt2);
pti = [pttx(:) ptty(:)];
ptt1 = linspace(left, right, (right - left) / (top - bottom) * nb)';
ptbb = [ptt1 bottom*ones(size(ptt1))];
ptbi = [zeros(nb, 1) linspace(bottom, top, nb)'];
ptb = [ptbb; ptbi];

part = tic;
% The forcing vanishes, so r_init is fixed but the full candidate bank
% must still be computed before choosing subsequent neuron scales.
T = 1 / Fs;
[tx, ty] = ndgrid(left : T : right, bottom : T : top);
L1 = length(left : T : right);
L2 = length(bottom : T : top);

Wf = linspace(0, r, pw + 1);
Wf = Wf(2 : end);
[Wf1, Wf2] = meshgrid(Wf);
Wf = [Wf1(:)'; Wf2(:)'];

D2X = Wf(1, :) .* diff1_atv1([tx(:) - (left + right) / 2 ty(:) - (bottom + top) / 2] * Wf) + Wf(2, :) .* diff1_atv1([tx(:) - (left + right) / 2 ty(:) - (bottom + top) / 2] * Wf) .* (atv1([tx(:) - (left + right) / 2 ty(:) - (bottom + top) / 2] * Wf));
P_weight = abs(fft2(reshape(D2X, L1, L2, pw ^ 2)));
P_weight = P_weight(1 : ((L1 + 1) / 2), 1 : ((L2 + 1) / 2), :);

[~, maxPwt] = max(P_weight, [], [1, 2], 'linear');
maxPwt = reshape(maxPwt, 1, pw ^ 2) - (0 : pw ^ 2 - 1) * ((L1 + 1) / 2) * ((L2 + 1) / 2);
maxPwt = [maxPwt - floor(maxPwt / ((L1 + 1) / 2)) * ((L1 + 1) / 2); floor(maxPwt / ((L2 + 1) / 2)) + 1];
clear D2X P_weight
r = r_init;

W = [unifrnd(-r(1), r(1), 1, m(1)); unifrnd(-r(2), r(2), 1, m(1))];
b = [unifrnd(left, right, 1, m(1)); unifrnd(bottom, top, 1, m(1))];
b = - sum(b .* W, 1);
rec.cost(1,1) = toc(part);

for k = 1:length(m)
    if k == 1
        rec.stage(k) = "initial";
        nPicard = max_it(1);
        part = tic;
        Ab = [atv1(ptbb * W + b); atv1(ptbi * W + b)];
        Fb = solu(ptb);

        Ur = zeros(m(1), 1);
    else
        rec.stage(k) = "width_" + string(k-1);
        nPicard = max_it(3);
        part = tic;
        X_lhs = reshape(W(1, :) .* diff1_atv1([tx(:) ty(:)] * W + b) * Ur + (W(2, :) .* diff1_atv1([tx(:) ty(:)] * W + b) * Ur) .* (atv1([tx(:) ty(:)] * W + b) * Ur), L1, L2);
        Y_lhs = fft2(X_lhs);
        P_lhs = abs(Y_lhs);
        P_lhs = P_lhs(1 : (L1 + 1) / 2, 1 : (L2 + 1) / 2);
        [~, maxrhs] = max(abs(P_lhs), [], "all");
        maxrhs = [maxrhs - floor(maxrhs / ((L1 + 1) / 2)) * ((L1 + 1) / 2); floor(maxrhs / ((L2 + 1) / 2)) + 1];
        I = [find(maxPwt(1, :) > maxrhs(1) & maxPwt(2, :) > maxrhs(2)) pw ^ 2];
        [~, r] = min(sum(maxPwt(:, I) .^ 2, 1));
        r = Wf(:, I(r));
        Ur = [Ur; zeros(m(k), 1)];

        W_add = [unifrnd(-r(1), r(1), 1, m(k)); unifrnd(-r(2), r(2), 1, m(k))];
        b_add = unifrnd(left, right, 2, m(k));
        b_add = - sum(b_add .* W_add, 1);
        W = [W, W_add];
        b = [b, b_add];
        rec.cost(k,2) = toc(part);
        part = tic;
        Ab = [Ab, atv1(ptb * W_add + b_add)];
    end

    V_atv1 = atv1(pti * W + b);
    V_diff1_atv1 = diff1_atv1(pti * W + b);
    V_diff1_atv1_1 = W(1, :) .* V_diff1_atv1;
    V_diff1_atv1_2 = W(2, :) .* V_diff1_atv1;
    rec.cost(k,5) = toc(part);
    rec.range(k,:) = r(:).';
    for j = 1:nPicard
        part = tic;
        Ai = V_diff1_atv1_1 + V_atv1 * Ur .* V_diff1_atv1_2;

        A = [Ai; eta0 * Ab];
        F = [zeros(size(pti, 1), 1); eta0 * Fb];
        rec.cost(k,5) = rec.cost(k,5) + toc(part);
        part = tic;
        Ur = agrann.solve_output_layer(A, F);
        rec.cost(k,6) = rec.cost(k,6) + toc(part);
        rec.calls(k) = rec.calls(k) + 1;
        rec.picard(k) = rec.picard(k) + 1;
    end
    [rec.rows(k),rec.dof(k)] = size(A);
    % Integrate the pointwise absolute difference as in (5.20).
    part = tic;
    current = atv1(err_pt * W + b) * Ur;
    if k > 1
        rec.stop(k) = err_wt' * abs(current - OLD);
    end
    OLD = current;
    stop = k > 1 && rec.stop(k) < stopTolerance;
    rec.cost(k,2) = rec.cost(k,2) + toc(part);
    predictions{k} = current;
    rec.elapsed(k) = setup + toc(wall);
    if stop, break, end
end
lastWidth = k;
k = lastWidth + 1;
part = tic;
m = sum(m(1:lastWidth));
I2 = find(Ur == 0);
m2 = size(I2, 1);
pruned = m2;
if m2 < m_add
    I2 = [I2; (m + 1 : m + m_add - m2)'];
    m = m + m_add - m2;
    m2 = m_add;
end

I1 = (1 : m)';
I1(ismember(I1, I2)) = [];
[~, I] = sort((W(1, :) .* diff1_atv1(pti * W + b) * Ur) .^ 2 + (W(2, :) .* diff1_atv1(pti * W + b) * Ur) .^ 2);
I = I(end - m2 + 1:end);
grad = unifrnd(-grad_random, grad_random, 2, m2);
G = sqrt(sum(grad .^ 2, 1));
V = (atv1(pti(I, :) * W + b) * Ur)';

grad = scale2 * grad;
rec.cost(k,3) = toc(part);

% Assemble the shared quantities once for both fits. The second pass
% measures only the extra work for the discontinuous activation.
part = tic;
V_diff1_atv1_0 = diff1_atv1(pti * W + b);
V_diff1_atv1_1 = W(1, :) .* V_diff1_atv1_0;
V_diff1_atv1_2 = W(2, :) .* V_diff1_atv1_0;

V_atv0_1 = atv0(grad(1, :) .* (pti(:, 1) - pti(I, 1)'));
V_atv0_2 = atv0(grad(2, :) .* (pti(:, 2) - pti(I, 2)'));
V_diff1_atv0_1 = grad(1, :) .* diff1_atv0(grad(1, :) .* (pti(:, 1) - pti(I, 1)'));
V_diff1_atv0_2 = grad(2, :) .* diff1_atv0(grad(2, :) .* (pti(:, 2) - pti(I, 2)'));

V_atv2_0 = V_atv1 * Ur * G - V .* G;
rec.cost(k,5) = toc(part);
for variant = 1:2
    k = lastWidth + variant;
    rec.range(k,:) = [grad_random,grad_random];
    part = tic;
    if variant == 1
        rec.stage(k) = "layer_gaussian";
        act = atv21;
        der = diff1_atv21;
    else
        rec.stage(k) = "layer_discontinuous";
        act = atv22;
        der = diff1_atv22;
    end
    Ab(:, I2) = atv0(grad(1, :) .* (ptb(:, 1) - pti(I, 1)')) .* atv0(grad(2, :) .* (ptb(:, 2) - pti(I, 2)')) .* act(atv1(ptb * W + b) * Ur * G - V .* G);
    Ur_new = [Ur; zeros(m - numel(Ur), 1)];
    V_atv2 = act(V_atv2_0);
    V_diff1_atv2_0 = der(V_atv2_0) .* G;
    V_diff1_atv2_1 = V_diff1_atv2_0 .* (V_diff1_atv1_1 * Ur);
    V_diff1_atv2_2 = V_diff1_atv2_0 .* (V_diff1_atv1_2 * Ur);
    rec.cost(k,5) = rec.cost(k,5) + toc(part);
    for i = 1:max_it(6)
        part = tic;
        Un = V_atv1(:, I1) * Ur_new(I1) + V_atv0_1 .* V_atv0_2 .* V_atv2 * Ur_new(I2);
        Unx = V_diff1_atv1_2(:, I1) * Ur_new(I1) + V_atv0_1 .* (V_diff1_atv0_2) .* V_atv2 * Ur_new(I2) + ...
                                                   V_atv0_1 .* V_atv0_2 .* V_diff1_atv2_2 * Ur_new(I2);
        Ai(:, I1) = V_diff1_atv1_1(:, I1) + Un .* V_diff1_atv1_2(:, I1) + V_atv1(:, I1) .* Unx;

        Ai(:, I2) = V_diff1_atv0_1 .* V_atv0_2 .* V_atv2 + V_atv0_1 .* V_atv0_2 .* V_diff1_atv2_1 + ...
              Un .* (V_atv0_1 .* (V_diff1_atv0_2) .* V_atv2 + V_atv0_1 .* V_atv0_2 .* V_diff1_atv2_2) + ...
              V_atv0_1 .* V_atv0_2 .* V_atv2 .* Unx;

        Fi = Un .* Unx;

        A = [Ai; eta0 * Ab];
        F = [Fi; eta0 * Fb];
        rec.cost(k,5) = rec.cost(k,5) + toc(part);
        part = tic;
        Ur_new = agrann.solve_output_layer(A, F);
        rec.cost(k,6) = rec.cost(k,6) + toc(part);
        rec.calls(k) = rec.calls(k) + 1;
        rec.newton(k) = rec.newton(k) + 1;
    end
    [rec.rows(k),rec.dof(k)] = size(A);
    if variant == 1
        Ur_new0 = Ur_new;
    else
        Ur_disc = Ur_new;
    end
    rec.elapsed(k) = setup + toc(wall);
end

% Charge the Gaussian evaluation on the quadrature rule to domain splitting.
k = lastWidth + 3;
clear A Ai Ab V_atv0_1 V_atv0_2 V_atv2 V_atv2_0 V_diff1_atv0_1 V_diff1_atv0_2
clear V_diff1_atv2_0 V_diff1_atv2_1 V_diff1_atv2_2 V_atv1 V_diff1_atv1_0
rec.stage(k) = "split_RH";
part = tic;
V_err0_1 = atv0(grad(1, :) .* (err_pt(:, 1) - pti(I, 1)'));
V_err0_2 = atv0(grad(2, :) .* (err_pt(:, 2) - pti(I, 2)'));
V_err1 = atv1(err_pt * W + b);
V_err2 = atv21(V_err1 * Ur * G - V .* G);
U_gaussian_quad = V_err1(:, I1) * Ur_new0(I1) + ...
    V_err0_1 .* V_err0_2 .* V_err2 * Ur_new0(I2);
mid = (min(U_gaussian_quad) + max(U_gaussian_quad)) / 2;
predictions{lastWidth+1} = U_gaussian_quad;
V_err1 = atv1(pti * W + b);
TTTT = V_err1(:, I1) * Ur_new0(I1) + atv0(grad(1, :) .* (pti(:, 1) - pti(I, 1)')) .* atv0(grad(2, :) .* (pti(:, 2) - pti(I, 2)')) .* atv2(V_err1 * Ur * G - V .* G) * Ur_new0(I2);
Ii1 = TTTT < mid;
Ii2 = TTTT > mid;

V_err1 = atv1(ptb * W + b);
TTTT = V_err1(:, I1) * Ur_new0(I1) + atv0(grad(1, :) .* (ptb(:, 1) - pti(I, 1)')) .* atv0(grad(2, :) .* (ptb(:, 2) - pti(I, 2)')) .* atv2(V_err1 * Ur * G - V .* G) * Ur_new0(I2);
Ib1 = TTTT < mid;
Ib2 = TTTT > mid;
% Keep the 501-by-501 activation grid for interface detection only.
[X, Y] = meshgrid(linspace(left, right, 501), linspace(bottom, top, 501));
V_err1 = atv1([X(:) Y(:)] * W + b);
TTTT = V_err1(:, I1) * Ur_new0(I1) + atv0(grad(1, :) .* (X(:) - pti(I, 1)')) .* atv0(grad(2, :) .* (Y(:) - pti(I, 2)')) .* atv2(V_err1 * Ur * G - V .* G) * Ur_new0(I2);
% Preserve the shared first-layer parameters for the comparison fit's error.
Wbase = W;
bbase = b;
Ubase = Ur;
m = 500;
Ur = zeros(2 * m, 1);

r = 2;
W = unifrnd(-r, r, 2, m);
b = [unifrnd(left, right, 1, m); unifrnd(bottom, top, 1, m)];
b = - sum(b .* W, 1);

U_split_grid = reshape(TTTT, size(X));
t_detect = X(1, :)';
x_detect = nan(size(t_detect));

for it = 1 : length(t_detect)
    q = U_split_grid(:, it) - mid;
    j = find(q(1:end-1) .* q(2:end) <= 0, 1, 'first');

    if ~isempty(j)
        y1 = Y(j, it);
        y2 = Y(j + 1, it);
        q1 = q(j);
        q2 = q(j + 1);

        if abs(q2 - q1) > 1e-12
            x_detect(it) = y1 - q1 * (y2 - y1) / (q2 - q1);
        else
            x_detect(it) = 0.5 * (y1 + y2);
        end
    end
end

valid = isfinite(x_detect) & t_detect > left + eps & t_detect < right - eps;
t_RH = t_detect(valid);
x_detect = x_detect(valid);

s_est = (t_RH' * x_detect) / (t_RH' * t_RH);
x_RH = s_est * t_RH;
pt_RH = [t_RH, x_RH];
rec.cost(k,4) = toc(part);
rec.range(k,:) = [r,r];

part = tic;
eta_RH = eta0;
B_RH = atv1(pt_RH * W + b);
A_RH = [B_RH, B_RH];
F_RH = 2 * s_est * ones(length(t_RH), 1);
V_atv1 = atv1(pti * W + b);
V_diff1_atv1 = diff1_atv1(pti * W + b);
V_diff1_atv1_1 = W(1, :) .* V_diff1_atv1;
V_diff1_atv1_2 = W(2, :) .* V_diff1_atv1;
V_atv1 = blkdiag(V_atv1(Ii1, :), V_atv1(Ii2, :));
V_diff1_atv1_1 = blkdiag(V_diff1_atv1_1(Ii1, :), V_diff1_atv1_1(Ii2, :));
V_diff1_atv1_2 = blkdiag(V_diff1_atv1_2(Ii1, :), V_diff1_atv1_2(Ii2, :));
Ab = atv1(ptb * W + b);
Ab = blkdiag(Ab(Ib1, :), Ab(Ib2, :));
Fb = [solu(ptb(Ib1, :)); solu(ptb(Ib2, :))];
rec.cost(k,5) = toc(part);
for i = 1:max_it(7)
    part = tic;
    Ai = V_diff1_atv1_1 + V_atv1 * Ur .* V_diff1_atv1_2;

    A = [Ai; eta0 * Ab; eta_RH * A_RH];
    F = [zeros(size(Ai, 1), 1); eta0 * Fb; eta_RH * F_RH];
    rec.cost(k,5) = rec.cost(k,5) + toc(part);
    part = tic;
    Ur = agrann.solve_output_layer(A, F);
    rec.cost(k,6) = rec.cost(k,6) + toc(part);
    rec.calls(k) = rec.calls(k) + 1;
    rec.picard(k) = rec.picard(k) + 1;
end
[rec.rows(k),rec.dof(k)] = size(A);
rec.elapsed(k) = setup + toc(wall);

% These coarse-grid diagnostics are evaluated after the last timed solve.
% The manuscript uses segmented integration for the split solution.
V_err1 = atv1(err_pt * Wbase + bbase);
predictions{lastWidth+2} = V_err1(:, I1) * Ur_disc(I1) + ...
    V_err0_1 .* V_err0_2 .* atv22(V_err1 * Ubase * G - V .* G) * Ur_disc(I2);
Ie1 = U_gaussian_quad < mid;
Ie2 = U_gaussian_quad > mid;
for j = 1:k-1
    err = predictions{j} - U_err;
    rec.error(j) = sqrt((err_wt' * err.^2)/(err_wt' * U_err.^2));
end
V_err = atv1(err_pt * W + b);
V = - U_err;
V(Ie1) = V(Ie1) + V_err(Ie1, :) * Ur(1 : m);
V(Ie2) = V(Ie2) + V_err(Ie2, :) * Ur(m + 1: 2 * m);

err_L2_rel = sqrt(err_wt' * V .^ 2 / (err_wt' * U_err .^ 2));
rec.error(k) = err_L2_rel;
meta.source = 'experiments/example3_burgers/case4/Burgers1D_case4_ALL.m';
meta.interior = size(pti,1);
meta.boundary = size(ptb,1);
meta.penalty = eta0;
meta.candidates = pw^2;
meta.pruned = pruned;
meta.widthSchedule = num_neuron(1:lastWidth);
meta.newLayer = m2;
meta.quadratureSetup_s = quadratureSeconds;
meta.stopTolerance = stopTolerance;
meta.stopReached = stop;
meta.threshold = mid;
meta.gaussianRange = [min(U_gaussian_quad),max(U_gaussian_quad)];
meta.shockSpeed = s_est;
meta.RHpoints = numel(t_RH);
meta.splits = [nnz(Ii1),nnz(Ii2); nnz(Ib1),nnz(Ib2)];
meta.extraDiscontinuous_s = rec.elapsed(k-1)-rec.elapsed(k-2);
end
