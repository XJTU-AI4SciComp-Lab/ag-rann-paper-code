# Tests

From the repository root run the following MATLAB commands.

```matlab
startup
addpath('tests')
run_tests
```

For a check that uses archived measurements only, run
`test_paper_results`. To check complete solver outputs instead, use
`test_paper_results('generated',[2 3 4])` after generating the selected
tables. See [validation](../docs/validation.md) for coverage.
