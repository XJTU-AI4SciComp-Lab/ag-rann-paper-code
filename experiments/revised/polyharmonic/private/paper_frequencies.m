function ref = paper_frequencies()
%PAPER_FREQUENCIES Reference checks from the paragraph preceding Figure 15.
%   The solver selects the frequencies independently for every run.
ref = table([1;2;4;6;8],[1.5;1;1;0.5;1.5],[41.5;29.5;21.5;17.5;15], ...
    [28;22;21;20;24],'VariableNames',{'P','r_x','r_y','candidate_fft_count'});
end
