function reproduce_table_08(solver)
%REPRODUCE_TABLE_08 Run the Example 1 Case 4 parameter sweep.

if nargin < 1, solver = "dense"; end
project_root = fileparts(fileparts(mfilename("fullpath")));
addpath(project_root, "-begin");
startup();
directory = fullfile(project_root, "experiments", "example1_poisson", "case4");
before = path;
addpath(directory, "-begin");
cleanup = onCleanup(@() path(before)); %#ok<NASGU>
run(fullfile(directory, "case4.m"));
end
