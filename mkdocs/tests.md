# Running Tests

```bash
pip install -e ".[dev]"
python -m pytest tests/ -v                      # everything (GPU tests skip without CuPy)
python -m pytest tests/ -m "not slow"           # skip wall-clock sensitive checks
python -m pytest tests/ --cov=pyscsa --cov-report=html
```

## Layout

| File | Purpose |
|---|---|
| `test_math_correctness.py` | Operator, spectrum, quadrature, metrics, semi-classical limits, scaling law |
| `test_reference_equivalence.py` | Library vs slow independent reference implementations (`_reference.py`) |
| `test_regression.py` | One test per fixed defect, input validation, NumPy compatibility |
| `test_performance_guards.py` | Deterministic structural checks (operator cached, batched solvers) |
| `test_scsa1d.py`, `test_scsa2d.py`, `test_utils.py`, `test_visualization.py`, `test_gpu.py` | Original API tests |

## Standalone checks

```bash
python scripts/verify_math_correctness.py          # exit code != 0 on failure
python benchmarks/bench_performance.py --help      # before/after speed + accuracy
python examples/scripts/validate_against_analytic.py
```

See [Numerical Methods & Validation](numerics.md).
