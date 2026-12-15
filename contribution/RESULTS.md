# SCSA Corrections and Performance Improvements: Results

## Scope

This contribution is divided into three independently reviewable stages:

1. Mathematical correctness and numerical behavior.
2. Performance optimization and solver reliability.
3. Regression tests, independent references, and documentation.

Detailed evidence is retained under `improvements/fix-1/`, `fix-2/`, and `fix-3/`.

## 1. Mathematical correctness

The first stage addresses numerical and implementation defects:

- Corrected the odd-size second-derivative matrix diagonal in 1D and 2D.
- Corrected sampling-frequency scaling and physical eigenfunction normalization.
- Replaced the incorrect custom integration implementation with Simpson-compatible integration, including even sample counts.
- Corrected reconstruction metrics to compare against the caller's original signal.
- Added a PSNR fallback for non-positive reference signals.
- Fixed the unsupported `np.cot` usage in 2D.
- Prevented in-place mutation of caller-owned images and restored positivity shifts.
- Corrected eigenvalue-pair handling for nonzero lambda in 2D.

### Recorded verification

- Derivative operator maximum error: approximately 1.6e-3 before, 2e-14 after.
- Pöschl–Teller relative eigenvalue error: approximately 56 times the reference scale before, 3.8e-6 after.
- Custom integration maximum difference from SciPy: 0.41 before, 1.8e-15 after.

Evidence:
- [Before verification](../improvements/fix-1/evidence/verify_BEFORE_upstream.txt)
- [After verification](../improvements/fix-1/evidence/verify_AFTER_fix1.txt)
- [Semi-classical before](../improvements/fix-1/evidence/semiclassical_BEFORE_upstream.txt)
- [Semi-classical after](../improvements/fix-1/evidence/semiclassical_AFTER_fix1.txt)

## 2. Performance and reliability

The second stage introduces:

- Bounded LRU caching for operator matrices.
- Toeplitz-based matrix construction.
- A shared 1D solver path and reduced temporary allocations.
- A lean C-SCSA search path.
- Batched eigendecomposition and vectorized 2D/windowed synthesis.
- Compatibility fallback for NumPy versions without `np.trapezoid`.
- Input validation for invalid dimensions, non-finite values, and invalid parameters.
- Defined behavior for pixels not covered by windowed reconstruction.

### Recorded benchmark results

Median of seven runs on a single-vCPU environment:

| Workload | Upstream | Updated | Speedup |
|---|---:|---:|---:|
| 1D, n=256 | 11.5 ms | 5.4 ms | 2.13x |
| 1D, n=512 | 51.6 ms | 30.7 ms | 1.68x |
| 1D, n=1024 | 259 ms | 211 ms | 1.23x |
| C-SCSA, n=256 | 391 ms | 210 ms | 1.86x |
| C-SCSA, n=512 | 1749 ms | 1324 ms | 1.32x |
| Batch of 30, n=256 | 308 ms | 168 ms | 1.83x |
| 2D, 32x32 | 62 ms | 6.5 ms | 9.6x |
| 2D, 64x64 | 721 ms | 42.9 ms | 16.8x |
| Windowed 64x64 | 2643 ms | 82.5 ms | 32x |

Maximum relative output differences recorded in the benchmark were between 1e-16 and 1e-14.

### Limitations

The largest speedups occur in 2D and windowed workloads. The 1D solver remains dominated by dense symmetric eigendecomposition. Alternative eigensolver drivers were benchmarked but did not provide a reliable improvement.

Benchmark timings are environment-dependent and should be reproduced on the reviewer's hardware.

Evidence:
- [Upstream vs updated benchmark](../improvements/fix-2/evidence/compare_upstream_vs_fix2.txt)
- [Fix 1 vs Fix 2 benchmark](../improvements/fix-2/evidence/compare_fix1_vs_fix2.txt)
- [Rejected eigensolver alternatives](../improvements/fix-2/evidence/eigensolver_alternatives_REJECTED.txt)
- [Result object compatibility](../improvements/fix-2/evidence/result_object_api_compat_upstream_vs_fix2.txt)

## 3. Tests and regression coverage

The third stage adds 195 tests covering:

- Spectral differentiation and operator properties.
- Analytic Pöschl–Teller bound states.
- Semi-classical identities and reconstruction convergence.
- Amplitude scaling, quadrature, and normalization.
- Independent 1D, 2D, and windowed reference equivalence.
- Regression cases for the identified defects.
- Performance guards for caching and batched execution.

### Recorded test results

- Updated tree: 246 passed, 0 failed, 24 skipped (GPU).
- New tests against upstream: 118 failures exposing the targeted defects.

These are results recorded in the supplied evidence files, not a claim that the tests were rerun in the current Termux environment.

Evidence:
- [Full suite on updated tree](../improvements/fix-3/evidence/full_suite_on_fix3_tree.txt)
- [New tests against upstream](../improvements/fix-3/evidence/new_tests_on_UPSTREAM_expose_defects.txt)
- [Analytic validation output](../improvements/fix-3/evidence/validate_example_output.txt)

## Reproducibility

The repository includes scripts and benchmark code for reproducing the checks:

- `scripts/verify_math_correctness.py`
- `benchmarks/bench_performance.py`
- `examples/scripts/validate_against_analytic.py`

Run the test suite in an environment with the project's development dependencies installed.
