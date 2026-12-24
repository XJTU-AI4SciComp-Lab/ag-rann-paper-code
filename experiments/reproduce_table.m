function reproduce_table(number,varargin)
%REPRODUCE_TABLE Execute a numbered computation from the revised manuscript.
%   startup; reproduce_table(4)     % five paired Poisson seeds
%   reproduce_table(8,'incremental') % optional lower-memory block QR
%   reproduce_table(10,[6 7],1000)   % both geometries at M=1000
%   The four parameter-only tables have no numerical output of their own.
validateattributes(number,{'numeric'},{'integer','positive','scalar','<=',19});
oldWarnings=warning;
oldRng=rng;
cleanupWarnings=onCleanup(@()warning(oldWarnings)); %#ok<NASGU>
cleanupRng=onCleanup(@()rng(oldRng)); %#ok<NASGU>
switch number
    case {1,11,12,19}
        fprintf('Table %d lists solver inputs. See docs/reproduction.md for its drivers.\n',number);
    case 2
        run_experiment("example1_case1_growth");
    case 3
        reproduce_table_03();
    case 4
        run_experiment("example1_sensitivity",varargin{:});
    case 5
        reproduce_table_05_ifem();
    case 6
        run_experiment("example1_case3");
    case 7
        run_experiment("timings","poisson",varargin{:});
    case 8
        reproduce_table_08(varargin{:});
    case 9
        run_experiment("example1_peaks_seeds",varargin{:});
    case 10
        run_experiment("example1_afcm",varargin{:});
    case 13
        run_experiment("example4_case1_growth",false);
    case 14
        run_experiment("example4_growth_seeds",varargin{:});
    case 15
        reproduce_table_15();
    case 16
        run_experiment("example4_sensitivity",varargin{:});
    case 17
        run_experiment("example4_case4_all",false);
    case 18
        run_experiment("timings","burgers",varargin{:});
end
end
