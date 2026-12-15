"""
Regression tests: one (or more) per defect fixed in the 1.1.x -> next series.
Each test documents the defect it guards against.
"""
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from pyscsa import SCSA1D, SCSA2D
from pyscsa.core import simp_integral

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestOddLengthSignals:
    """Odd N used a second-derivative matrix with the wrong diagonal (-1/12 instead of +1/12)."""

    @pytest.mark.parametrize("n", [65, 101, 201])
    def test_reconstruction_quality_does_not_depend_on_parity(self, n):
        x = np.linspace(-10, 10, n)
        y = 2 / np.cosh(x) ** 2
        errs = []
        for m in (n - 1, n):                       # neighbouring even / odd sizes
            xx = np.linspace(-10, 10, m)
            yy = 2 / np.cosh(xx) ** 2
            r = SCSA1D().reconstruct(yy, h=0.25)
            errs.append(np.linalg.norm(r.reconstructed - yy) / np.linalg.norm(yy))
        assert abs(errs[0] - errs[1]) < 0.05 * max(errs)

    def test_odd_and_even_operators_agree_with_the_exact_spectrum(self):
        for n in (64, 65):
            D = SCSA1D()._create_delta_matrix(n, 1.0)
            m = np.abs(np.fft.fftfreq(n, d=1.0 / n))
            np.testing.assert_allclose(np.sort(np.linalg.eigvalsh(D)), np.sort(-(m * 2 * np.pi / n) ** 2), atol=1e-10)


class TestSamplingFrequency:
    """fe scaled the operator by (feh/fe)^2 instead of (feh*fe)^2 and normalised with dx=fe."""

    def test_reconstruction_is_invariant_to_resolution_when_h_is_in_physical_units(self):
        # the same physical signal sampled with two spacings must give the same y_h(x)
        def run(N):
            dx = 40.0 / N
            x = (np.arange(N) - N // 2) * dx
            y = 2 / np.cosh(x) ** 2
            return x, SCSA1D(fe=1.0 / dx).reconstruct(y, h=0.2).reconstructed
        x1, r1 = run(512)
        x2, r2 = run(1024)
        np.testing.assert_allclose(r1, np.interp(x1, x2, r2), atol=2e-3)

    def test_eigenfunction_normalisation_uses_the_sample_spacing(self):
        dx = 0.1
        x = (np.arange(256) - 128) * dx
        r = SCSA1D(fe=1 / dx).reconstruct(2 / np.cosh(x) ** 2, h=0.3)
        quad = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        np.testing.assert_allclose(quad(r.eigenfunctions ** 2, dx=dx, axis=0), 1.0, atol=1e-10)


class TestSimpsonQuadrature:
    """The hand-written Simpson recurrence integrated constants wrongly (e.g. 4.8667 vs 4.9)."""

    def test_constant_function(self):
        assert simp_integral(np.ones((50, 1)), 0.1)[0] == pytest.approx(4.9)

    def test_custom_normalisation_method_gives_unit_norm(self):
        x = np.linspace(-8, 8, 301)
        psi = np.exp(-x ** 2 / 2)[:, None]
        out = SCSA1D().normalize_eigenfunctions(psi, dx=x[1] - x[0], method="custom")
        assert np.sum(out[:, 0] ** 2) * (x[1] - x[0]) == pytest.approx(1.0, abs=1e-3)


class TestMetricsBaseline:
    """Metrics compared the shifted input with the un-shifted reconstruction (37x wrong MSE)."""

    def test_negative_signal_mse_is_not_inflated_by_the_baseline_shift(self):
        x = np.linspace(-10, 10, 200)
        y = -2 / np.cosh(x) ** 2
        r = SCSA1D().reconstruct(y, h=0.3)
        assert r.metrics["mse"] < np.mean(y ** 2)         # upstream reported 5.57 here, 20x the signal power
        assert r.metrics["mse"] == pytest.approx(np.mean((y - r.reconstructed) ** 2), rel=1e-10)


class TestSCSA2DDefects:
    def test_odd_sized_images_no_longer_raise(self, rng):
        """np.cot does not exist: every odd-sized image raised AttributeError."""
        for shape in [(9, 9), (9, 12), (11, 10)]:
            r = SCSA2D(gmma=2.0).reconstruct(0.2 + rng.random(shape), h=0.4)
            assert r.reconstructed.shape == shape and np.all(np.isfinite(r.reconstructed))

    def test_input_image_is_not_modified(self, rng):
        """image -= min_image mutated the caller's array in place."""
        im = rng.random((10, 10)) - 0.5
        before = im.copy()
        SCSA2D(gmma=2.0).reconstruct(im, h=0.4)
        np.testing.assert_array_equal(im, before)

    def test_integer_images_are_accepted_and_not_modified(self):
        im = (np.arange(100).reshape(10, 10) % 17).astype(np.uint8)
        before = im.copy()
        r = SCSA2D().reconstruct(im, h=2.0)
        np.testing.assert_array_equal(im, before)
        assert np.all(np.isfinite(r.reconstructed))

    def test_positivity_shift_is_undone(self, rng):
        """The reconstruction of an image with negative pixels lived on the shifted baseline."""
        im = rng.random((12, 12)) - 0.3
        r = SCSA2D(gmma=2.0).reconstruct(im, h=0.3)
        assert abs(r.reconstructed.mean() - im.mean()) < 0.15

    def test_nonzero_lambda_is_finite(self, rng):
        """With lambda != 0 non-contributing pairs produced NaN (fractional gamma) or wrong positive terms."""
        r = SCSA2D(gmma=1.5).reconstruct(0.2 + rng.random((8, 8)), h=0.5, lambda_g=0.05)
        assert np.all(np.isfinite(r.reconstructed))


class TestWindowedReconstruction:
    def test_uncovered_pixels_keep_their_input_value_instead_of_uninitialised_memory(self):
        """np.divide(..., where=...) without out= left pixels outside every window uninitialised."""
        im = np.full((13, 13), 0.7)                     # (13-6) % 4 != 0 -> last rows/cols uncovered
        for _ in range(5):                              # uninitialised memory varies between calls
            out = SCSA2D(gmma=2.0).reconstruct_windowed(im, h=0.5, window_size=6, stride=4)
            assert np.all(np.isfinite(out))
        assert np.all(out[12, :] == 0.7) and np.all(out[:, 12] == 0.7)

    def test_window_larger_than_image_is_rejected(self):
        with pytest.raises(ValueError, match="window_size"):
            SCSA2D().reconstruct_windowed(np.ones((5, 5)), window_size=8)

    @pytest.mark.parametrize("kw", [{"window_size": 0}, {"stride": 0}])
    def test_degenerate_window_parameters_are_rejected(self, kw):
        with pytest.raises(ValueError):
            SCSA2D().reconstruct_windowed(np.ones((8, 8)), **kw)

    def test_negative_pixels_inside_windows_are_restored_per_window(self, rng):
        im = rng.random((10, 10)) - 0.4
        out = SCSA2D(gmma=2.0).reconstruct_windowed(im, h=0.4, window_size=5, stride=5)
        assert abs(out.mean() - im.mean()) < 0.2


class TestInputValidation:
    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_non_finite_signals_raise_a_clear_error(self, bad):
        y = np.ones(32)
        y[5] = bad
        with pytest.raises(ValueError, match="NaN or infinite"):
            SCSA1D().reconstruct(y)

    def test_empty_signal_raises(self):
        with pytest.raises(ValueError, match="empty"):
            SCSA1D().reconstruct(np.array([]))

    @pytest.mark.parametrize("h", [0.0, -1.0, np.nan])
    def test_non_positive_h_raises(self, h):
        with pytest.raises(ValueError, match="h must be positive"):
            SCSA1D().reconstruct(np.ones(16), h=h)
        with pytest.raises(ValueError, match="h must be positive"):
            SCSA2D().reconstruct(np.ones((8, 8)), h=h)

    def test_non_finite_images_raise(self):
        im = np.ones((8, 8))
        im[2, 3] = np.nan
        with pytest.raises(ValueError, match="NaN or infinite"):
            SCSA2D().reconstruct(im)

    def test_1d_array_is_rejected_by_2d_solver(self):
        with pytest.raises(ValueError, match="2-dimensional"):
            SCSA2D().reconstruct(np.ones(16))

    def test_c_scsa_rejects_constant_and_too_short_signals(self):
        with pytest.raises(ValueError, match="constant"):
            SCSA1D().filter_with_c_scsa(np.ones(64))
        with pytest.raises(ValueError, match="too short"):
            SCSA1D().filter_with_c_scsa(np.arange(5.0))

    def test_c_scsa_rejects_invalid_h_range(self):
        with pytest.raises(ValueError, match="h_range"):
            SCSA1D().filter_with_c_scsa(np.sin(np.linspace(0, 6, 64)), h_range=(1.0, 0.5))

    def test_no_bound_state_returns_the_input_with_a_warning(self):
        y = np.zeros(32)                      # H = -h^2 D >= 0: no negative eigenvalue
        with pytest.warns(UserWarning, match="No eigenvalues"):
            r = SCSA1D().reconstruct(y, h=1.0)
        assert r.num_eigenvalues == 0
        np.testing.assert_array_equal(r.reconstructed, y)


class TestNumpyCompatibility:
    def test_pyscsa_works_when_numpy_has_no_trapezoid(self):
        """np.trapezoid exists only in NumPy >= 2.0 but the package supports numpy >= 1.19."""
        code = (
            "import numpy as np\n"
            "import scipy.special, scipy.linalg, scipy.integrate, scipy.signal, scipy.sparse\n"
            "import matplotlib.pyplot\n"                      # third-party imports first: scipy itself needs np.trapezoid
            "legacy = getattr(np, 'trapz', None) or np.trapezoid\n"
            "np.trapz = legacy\n"
            "if hasattr(np, 'trapezoid'): del np.trapezoid\n"
            "import pyscsa\n"
            "x = np.linspace(-10, 10, 96)\n"
            "y = 2 / np.cosh(x) ** 2 + 0.01 * np.sin(31 * x)\n"
            "s = pyscsa.SCSA1D()\n"
            "assert s.reconstruct(y, h=0.5).num_eigenvalues > 0\n"
            "s.filter_with_c_scsa(y, n_h=8)\n"
            "print('OK')\n"
        )
        env = {"PYTHONPATH": str(REPO_ROOT), "MPLBACKEND": "Agg", "PATH": "/usr/bin:/bin"}
        import os
        env = {**os.environ, **env}
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
        assert out.returncode == 0 and "OK" in out.stdout, out.stderr


class TestCSCSAParameters:
    def test_selected_h_is_independent_of_signal_amplitude(self):
        """Documented property of the amplitude normalisation."""
        x = np.linspace(-10, 10, 160)
        rng = np.random.default_rng(0)
        y = 2 / np.cosh(x) ** 2 + 0.03 * rng.standard_normal(160)
        a = SCSA1D().filter_with_c_scsa(y)
        b = SCSA1D().filter_with_c_scsa(40.0 * y)
        assert b.optimal_h == pytest.approx(np.sqrt(40.0) * a.optimal_h, rel=1e-9)
        np.testing.assert_allclose(b.reconstructed, 40.0 * a.reconstructed, rtol=1e-7, atol=1e-7)

    def test_diagnostics_are_exposed_and_consistent(self):
        x = np.linspace(-10, 10, 128)
        y = 2 / np.cosh(x) ** 2 + 0.03 * np.random.default_rng(1).standard_normal(128)
        r = SCSA1D().filter_with_c_scsa(y, n_h=12)
        assert len(r.h_values) == len(r.costs) == 12
        assert r.optimal_h == pytest.approx(r.h_values[int(np.argmin(r.costs))])
        assert r.sigma_hat > 0

    def test_custom_cost_function_is_used(self):
        y = np.sin(np.linspace(0, 6, 64)) + 2
        seen = []

        def cost(sig, rec, h):
            seen.append(h)
            return abs(h - 1.0)

        r = SCSA1D().filter_with_c_scsa(y, h_range=(0.2, 3.0), n_h=9, cost_fn=cost)
        assert len(seen) == 9
        assert r.optimal_h == pytest.approx(min(r.h_values, key=lambda v: abs(v - 1.0)))

    def test_edge_of_range_selection_warns(self):
        y = np.sin(np.linspace(0, 6, 64)) + 2
        with pytest.warns(RuntimeWarning, match="edge of the search range"):
            SCSA1D().filter_with_c_scsa(y, h_range=(0.2, 3.0), n_h=9, cost_fn=lambda s, r, h: h)
