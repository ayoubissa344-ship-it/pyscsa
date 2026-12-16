# Numerical Methods & Validation

## Discretisation

The operator \(-h^2\,d^2/dx^2 - y(x)\) is discretised on the \(N\) samples with the **Fourier (spectral) second-derivative matrix** of the periodic grid, which is exact for trigonometric polynomials:

\[
D_{ij} = -\frac{(-1)^{k}}{2\sin^2(k\,\Delta\theta/2)}\ (N\text{ even}),\qquad
D_{ij} = -\frac{(-1)^{k}\cos(k\Delta\theta/2)}{2\sin^2(k\Delta\theta/2)}\ (N\text{ odd}),\quad k=|i-j|,\ \Delta\theta = 2\pi/N
\]

with diagonal \(-\pi^2/(3\Delta\theta^2) - 1/6\) (even \(N\)) or \(-\pi^2/(3\Delta\theta^2) + 1/12\) (odd \(N\)). Multiplying by \((f_e\,\Delta\theta)^2\) gives \(d^2/dx^2\) for samples spaced \(1/f_e\) apart.

!!! warning "Behaviour changes in this release"
    * **Odd-length signals** used `-1/12` on the diagonal (wrong sign). Results for odd \(N\) change.
    * **`fe`** is the *sampling frequency* (spacing \(dx = 1/f_e\)). The operator was scaled by \((\Delta\theta/f_e)^2\) instead of \((\Delta\theta\, f_e)^2\), and eigenfunctions were normalised with `dx = fe`. Results for `fe != 1` change; `fe = 1` (default) is unaffected apart from the items above. If you passed `fe` meaning a spacing, pass `1/spacing`.
    * `metrics` are now computed against your original (un-shifted) signal/image.
    * `SCSA2D.reconstruct` no longer modifies its input, undoes the positivity shift, and works for odd sizes.

## Eigenfunction normalisation

`normalize_eigenfunctions` enforces \(\int \psi^2\,dx = 1\) with Simpson (`'scipy'`, `'custom'`) or trapezoidal rule. The `'custom'` routine (`simp_integral`) is now a correct composite Simpson rule that agrees with `scipy.integrate.simpson`.

## Validation

All of the following are enforced in `tests/` and use ground truths independent of the library:

| Property | Test |
|---|---|
| \(D\) equals the FFT spectral derivative (even/odd \(N\)); exact spectrum \(-(m\Delta\theta)^2\) | `test_math_correctness.py::TestSecondDerivativeOperator` |
| Poschl–Teller bound states reproduced (rel. error < 1e-4, even/odd \(N\), \(f_e \neq 1\)) | `TestBoundStates` |
| Weyl law, momentum identities, convergence as \(h\to0\) for \(\gamma\in\{0.5,1,2\}\) | `TestSemiClassicalLimits` |
| Equivariance \(y\to ky,\ h\to\sqrt k h\) | `TestScalingLaw` |
| Library equals slow reference implementations (1D, 2D, windowed) to 1e-7 | `test_reference_equivalence.py` |
| One regression test per fixed defect | `test_regression.py` |

Run `python scripts/verify_math_correctness.py` for a stand-alone report.

## Performance

* The \(N\times N\) operator is cached per `(N, fe)` (small LRU, per instance).
* The C-SCSA search uses an internal lean path (no metrics, no result object); the final reconstruction is the public one.
* 2D reconstruction and windowed processing run one **batched** `eigh` for all rows, one for all columns (and all windows), followed by a vectorised synthesis, replacing a Python quadruple loop.
* Dense symmetric eigendecomposition (\(O(N^3)\)) remains the bottleneck for long 1D signals. Partial spectra (`subset_by_value`) and other LAPACK drivers were benchmarked and were **not** faster, so they are not used.

Reproduce the benchmark (writes timings and outputs, then compares speed *and* accuracy):

```bash
PYTHONPATH=<old tree> python benchmarks/bench_performance.py run --label before --out-dir bench_out
PYTHONPATH=<new tree> python benchmarks/bench_performance.py run --label after  --out-dir bench_out
python benchmarks/bench_performance.py compare bench_out/before bench_out/after
```

## Reproducibility notes

* `add_noise(..., seed=...)` seeds NumPy's *global* generator; use your own `numpy.random.default_rng` when you need isolated streams.
* Timings depend on the BLAS/LAPACK build and the number of threads.
