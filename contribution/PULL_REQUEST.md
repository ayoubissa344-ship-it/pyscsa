# Correct SCSA numerical behavior, optimize solvers, and add regression coverage

## Summary

This pull request proposes three coordinated improvements to pyscsa:

1. Correct numerical and mathematical defects in the SCSA implementation.
2. Improve solver performance through caching, reduced allocations, and batched computation.
3. Add independent mathematical references, regression tests, validation scripts, and numerical documentation.

## Changes

### Mathematical corrections

- Correct odd-size second-derivative matrix construction in 1D and 2D.
- Correct sampling-frequency scaling and eigenfunction normalization.
- Replace the incorrect custom integration path with Simpson-compatible integration.
- Calculate reconstruction metrics against the original input.
- Handle non-positive PSNR reference ranges.
- Fix 2D reconstruction issues involving `np.cot`, input mutation, positivity shifts, and nonzero lambda.

### Performance improvements

- Add bounded LRU caching for operator matrices.
- Use Toeplitz-based operator construction.
- Reduce temporary allocations in 1D reconstruction.
- Simplify the C-SCSA search path.
- Batch eigendecomposition and vectorize 2D/windowed synthesis.
- Improve input validation and NumPy compatibility.

### Tests and documentation

- Add 195 tests for mathematical correctness, reference equivalence, regression, and performance guards.
- Add analytic validation and benchmark scripts.
- Expand numerical documentation and clarify behavior changes.
- Update CI to test multiple Python and NumPy combinations.

## Recorded validation

The supplied evidence records:

- Updated test tree: 246 passed, 0 failed, 24 skipped (GPU).
- New tests against upstream: 118 failures exposing existing defects.
- Benchmark speedups ranging from 1.23x to 32x across the listed workloads.
- Maximum relative benchmark output differences around 1e-14.

See `contribution/RESULTS.md` and the evidence under `improvements/`.

## Compatibility and limitations

- Intentional numerical behavior changes affect odd-sized inputs, `fe != 1`, metrics, and 2D reconstruction.
- The largest performance gains are in 2D and windowed workloads.
- Dense eigendecomposition remains the principal 1D performance bottleneck.
- Benchmark timings depend on hardware and runtime environment.

## Review approach

The changes are organized into three logical stages:

- Fix 1: mathematical correctness.
- Fix 2: performance and reliability.
- Fix 3: tests, regression coverage, and documentation.

Detailed technical notes are available in `contribution/REVIEW.md`.

## Reproduction

Install the project's development dependencies, then run:

```bash
python -m pytest tests/ -v --cov=pyscsa --cov-report=term-missing
python scripts/verify_math_correctness.py
python benchmarks/bench_performance.py
```

Benchmark results should be interpreted in the context of the execution environment.
