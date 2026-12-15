# Add Tests, Regression Suite, Docs

Stacked on Fix 2. New: `tests/{conftest,_reference,test_math_correctness,test_reference_equivalence,test_regression,test_performance_guards}.py`,
`mkdocs/numerics.md`, `examples/scripts/validate_against_analytic.py`. Modified: `mkdocs/theory.md`, `mkdocs/tests.md`, `mkdocs.yml`,
`pyproject.toml` (slow marker, pythonpath), `.github/workflows/tests.yml` (NumPy<2 / ≥2 matrix, coverage, verify script).

## Tests (195 new)
* **Math**: operator vs FFT derivative and exact spectrum; Pöschl–Teller bound states (even/odd N, fe≠1); Weyl law, momentum identities,
  convergence as h→0 (γ = 0.5, 1, 2); amplitude scaling law; quadrature; metrics.
* **Reference equivalence**: library vs slow independent 1D/2D/windowed implementations (1e-7).
* **Regression**: one per defect in Fixes 1–2, input validation, NumPy-without-`trapezoid` import.
* **Performance guards**: deterministic (operator built once, C-SCSA = n_h+1 `eigh` calls, batched 2D/windowed); one generous timing test marked `slow`.

## Results (`evidence/`)
* Fix-3 tree: **246 passed, 0 failed, 24 skipped (GPU)**.
* The 195 new tests on **upstream**: **118 fail** → they detect the defects (the rest pass on both).
## Docs
Theory page corrected (γ is the Riesz exponent, not 1/h²; C-SCSA cost matches the code; 2D sign; removed unsupported h/γ "typical ranges"),
new numerics page with the behaviour-change notes, runnable validation example (output in `evidence/`).
