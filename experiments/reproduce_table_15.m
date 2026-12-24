function reproduce_table_15()
%REPRODUCE_TABLE_15 Run the Example 4 Case 2 parameter sweep.

project_root = fileparts(fileparts(mfilename("fullpath")));
addpath(project_root, "-begin");
startup();
directory = fullfile(project_root, "experiments", "example3_burgers", "case2");
before = path;
addpath(directory, "-begin");
cleanup = onCleanup(@() path(before)); %#ok<NASGU>
run(fullfile(directory, "case2.m"));
end
