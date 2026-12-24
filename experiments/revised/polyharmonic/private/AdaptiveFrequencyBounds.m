function [r, info] = AdaptiveFrequencyBounds(rhs, operator_basis, left, right, Fs)
% Find anisotropic random-weight bounds with a small number of FFTs.

fine_step = 0.5;
max_expansions = 30;  % Safety guard, not a search bound.

num_fft_points = round((right - left) * Fs);
grid_1d = left + (0 : num_fft_points - 1) / Fs;
[tx, ty] = meshgrid(grid_1d, grid_1d);
points = [tx(:), ty(:)];
L = numel(grid_1d);
n_pos = floor(L / 2) + 1;

info = struct('target_frequency', [0, 0], ...
    'selected_frequency', [0, 0], 'candidate_fft_count', 0);

rhs_values = rhs(points);
if max(abs(rhs_values)) <= 1e-14
    r = [1; 1];
    return
end

target_frequency = dominant_frequency(rhs_values);
info.target_frequency = target_frequency;
frequency_cache = containers.Map('KeyType', 'char', 'ValueType', 'any');

% Start at the target FFT bin and expand only deficient directions.
r_current = max(1, ceil(target_frequency));
peak_current = candidate_peak(r_current);
for expansion = 1 : max_expansions
    if covers_target(peak_current)
        break
    end
    deficient = peak_current < target_frequency;
    r_current(deficient) = 2 * r_current(deficient);
    peak_current = candidate_peak(r_current);
end
if ~covers_target(peak_current)
    error('AdaptiveFrequencyBounds:SearchDidNotConverge', ...
        'Unable to bracket a frequency bound after %d expansions.', ...
        max_expansions);
end

% Integer coordinate bisection; every pass decreases r or terminates.
while true
    r_before_pass = r_current;
    for dim = 1 : 2
        lower = 0;
        upper = r_current(dim);
        while upper - lower > 1
            middle = floor((lower + upper) / 2);
            candidate = r_current;
            candidate(dim) = middle;
            candidate_frequency = candidate_peak(candidate);
            if covers_target(candidate_frequency)
                upper = middle;
                r_current = candidate;
                peak_current = candidate_frequency;
            else
                lower = middle;
            end
        end
    end
    if isequal(r_before_pass, r_current)
        break
    end
end

best_r = r_current;
best_peak = peak_current;
best_score = candidate_score(best_r, best_peak);

% Correct coordinate coupling in a 3-by-3 integer neighborhood.
for offset_x = -1 : 1
    for offset_y = -1 : 1
        consider_candidate(max(1, r_current + [offset_x, offset_y]));
    end
end

% Refine the selected integer candidate on a half-integer neighborhood.
refinement_center = best_r;
for offset_x = -fine_step : fine_step : fine_step
    for offset_y = -fine_step : fine_step : fine_step
        consider_candidate(max(fine_step, ...
            refinement_center + [offset_x, offset_y]));
    end
end

r = best_r(:);
info.selected_frequency = best_peak;

    function consider_candidate(candidate)
        peak = candidate_peak(candidate);
        if ~covers_target(peak)
            return
        end
        score = candidate_score(candidate, peak);
        if score(1) < best_score(1) || ...
                (score(1) == best_score(1) && score(2) < best_score(2))
            best_r = candidate;
            best_peak = peak;
            best_score = score;
        end
    end

    function score = candidate_score(candidate, peak)
        score = [sum((peak - target_frequency) .^ 2), sum(candidate .^ 2)];
    end

    function tf = covers_target(peak)
        tf = all(peak >= target_frequency);
    end

    function peak = candidate_peak(weight)
        weight = weight(:).';
        key = sprintf('%.1f,%.1f', weight(1), weight(2));
        if isKey(frequency_cache, key)
            peak = frequency_cache(key);
            return
        end
        peak = dominant_frequency(operator_basis(points, weight(:)));
        frequency_cache(key) = peak;
        info.candidate_fft_count = info.candidate_fft_count + 1;
    end

    function frequency = dominant_frequency(values)
        spectrum = abs(fft2(reshape(values, L, L)));
        spectrum = spectrum(1 : n_pos, 1 : n_pos);
        [~, index] = max(spectrum, [], 'all', 'linear');
        [row, col] = ind2sub([n_pos, n_pos], index);
        frequency = [col - 1, row - 1];
    end
end
