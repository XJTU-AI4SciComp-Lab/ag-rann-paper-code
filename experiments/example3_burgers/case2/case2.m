% Table 15. Both fits use exactly the same initial features at each width.
result = zeros(16,6);
directory = fullfile(agrann.project_root(),'experiments','revised','burgers_sensitivity');
original_path = path;
addpath(directory,'-begin');
try
    for i=1:4
        for j=1:4
            m1=500*i;
            m2=500*j;
            pair=burgers_layer_fit(1,m1,m2,[NaN,7],false);
            result(4*(i-1)+j,:)=[m1,pair(1,1),pair(1,3),m2,pair(1,2),pair(2,2)];
        end
    end
catch exception
    path(original_path)
    rethrow(exception)
end
path(original_path)
save(agrann.result_file('example3_burgers_case2','case2.mat'),'result')
metrics = array2table(result,'VariableNames',{'m1','initial','pruned','m2','gradient','random7'});
writetable(metrics,agrann.result_file('example3_burgers_case2','case2.csv'))
disp(metrics)
