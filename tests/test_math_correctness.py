"""
Mathematical / physical correctness of the SCSA implementation.

Every assertion is checked against a ground truth that does not come from the
library: exact spectral differentiation, closed-form quadrature, the analytic
Poschl-Teller spectrum, and the semi-classical limit theorems of SCSA.
"""
import numpy as np
import pytest
from scipy.integrate import simpson

from pyscsa import SCSA1D, SCSA2D
from pyscsa.core import SCSABase, simp_integral
from _reference import poschl_teller_eigenvalues, spectral_second_derivative_matrix


# --------------------------------------------------------------------------- operator
class TestSecondDerivativeOperator:
    @pytest.mark.parametrize("n", [8, 9, 16, 17, 64, 65, 100, 101, 256, 257])
    def test_matches_spectral_derivative(self, n):
        D = SCSA1D()._create_delta_matrix(n, fe=1.0)
        np.testing.assert_allclose(D, spectral_second_derivative_matrix(n), atol=1e-9 * n ** 2, rtol=0)

    @pytest.mark.parametrize("n", [32, 33, 128, 129])
    def test_exact_on_trigonometric_polynomials(self, n):
        theta = 2 * np.pi * np.arange(n) / n
        f = np.cos(3 * theta) + 0.5 * np.sin(5 * theta)
        d2_theta = -9 * np.cos(3 * theta) - 12.5 * np.sin(5 * theta)
        D = SCSA1D()._create_delta_matrix(n, fe=1.0)
        np.testing.assert_allclose(D @ f, (2 * np.pi / n) ** 2 * d2_theta, atol=1e-12)

    @pytest.mark.parametrize("n", [64, 65])
    def test_symmetric_negative_semidefinite_with_exact_spectrum(self, n):
        D = SCSA1D()._create_delta_matrix(n, fe=1.0)
        np.testing.assert_allclose(D, D.T, atol=1e-12)
        eig = np.sort(np.linalg.eigvalsh(D))
        feh = 2 * np.pi / n
        m = np.abs(np.fft.fftfreq(n, d=1.0 / n))
        expected = np.sort(-(m * feh) ** 2)
        np.testing.assert_allclose(eig, expected, atol=1e-10)
        assert eig.max() < 1e-10

    @pytest.mark.parametrize("fe", [0.25, 1.0, 3.0, 20.0])
    def test_scales_with_sampling_frequency_squared(self, fe):
        s = SCSA1D()
        np.testing.assert_allclose(s._create_delta_matrix(50, fe=fe), fe ** 2 * s._create_delta_matrix(50, fe=1.0),
                                   rtol=1e-12)

    @pytest.mark.parametrize("M", [12, 13, 31, 32])
    def test_2d_matrix_equals_1d_matrix(self, M):
        np.testing.assert_allclose(SCSA2D()._create_diff_matrix_2d(M),
                                   SCSA1D()._create_delta_matrix(M, fe=1.0), atol=1e-10)


# --------------------------------------------------------------------------- physics
class TestBoundStates:
    @pytest.mark.parametrize("N", [512, 513])
    @pytest.mark.parametrize("A,h", [(2.0, 0.5), (6.0, 0.4)])
    def test_poschl_teller_spectrum(self, N, A, h):
        dx = 40.0 / N
        x = (np.arange(N) - N // 2) * dx
        s = SCSA1D(fe=1.0 / dx)
        D = s._create_delta_matrix(N, fe=1.0 / dx)
        ev = np.sort(np.linalg.eigvalsh(-(h ** 2) * D - np.diag(A / np.cosh(x) ** 2)))
        exact = poschl_teller_eigenvalues(h, A)
        np.testing.assert_allclose(ev[: len(exact)], exact, rtol=1e-4)

    def test_eigenvalue_count_in_library_result_matches_analytic_count(self):
        N, dx, A, h = 512, 40.0 / 512, 2.0, 0.5
        x = (np.arange(N) - N // 2) * dx
        r = SCSA1D(fe=1.0 / dx).reconstruct(A / np.cosh(x) ** 2, h=h)
        assert r.num_eigenvalues == len(poschl_teller_eigenvalues(h, A))


class TestSemiClassicalLimits:
    """Theorems of SCSA (Laleg-Kirati et al.); tested for y = 2 sech^2 on a fine grid."""

    @pytest.fixture(scope="class")
    def problem(self):
        N, L = 1024, 40.0
        dx = L / N
        x = (np.arange(N) - N // 2) * dx
        y = 2.0 / np.cosh(x) ** 2
        return dx, y

    def _kappas(self, dx, y, h, gmma=0.5):
        r = SCSA1D(gmma=gmma, fe=1.0 / dx).reconstruct(y, h=h)
        lam = r.eigenvalues[r.eigenvalues < 0]
        return np.sqrt(-lam), r

    def test_weyl_law(self, problem):
        dx, y = problem
        target = simpson(np.sqrt(y), dx=dx) / np.pi
        kap, _ = self._kappas(dx, y, 0.05)
        assert abs(0.05 * len(kap) / target - 1) < 0.03

    def test_zeroth_and_third_momentum_identities(self, problem):
        dx, y = problem
        kap, _ = self._kappas(dx, y, 0.05)
        assert abs(0.05 * kap.sum() / (simpson(y, dx=dx) / 4) - 1) < 5e-3
        assert abs(0.05 * np.sum(kap ** 3) / (3 / 16 * simpson(y ** 2, dx=dx)) - 1) < 5e-3

    @pytest.mark.parametrize("gmma", [0.5, 1.0, 2.0])
    def test_reconstruction_converges_as_h_decreases(self, problem, gmma):
        dx, y = problem
        errs = []
        for h in (0.4, 0.2, 0.1, 0.05):
            r = SCSA1D(gmma=gmma, fe=1.0 / dx).reconstruct(y, h=h)
            errs.append(np.linalg.norm(r.reconstructed - y) / np.linalg.norm(y))
        assert errs[-1] < errs[0] / 5
        assert errs[-1] < 5e-3 if gmma == 0.5 else errs[-1] < 5e-2

    def test_number_of_eigenvalues_grows_as_h_decreases(self, problem):
        dx, y = problem
        counts = [len(self._kappas(dx, y, h)[0]) for h in (0.4, 0.2, 0.1, 0.05)]
        assert counts == sorted(counts) and counts[-1] > counts[0]

    def test_eigenfunction_n_has_n_minus_1_zeros(self, problem):
        dx, y = problem
        _, r = self._kappas(dx, y, 0.2)
        psi = r.eigenfunctions                       # columns ordered by increasing eigenvalue
        for n in range(psi.shape[1]):
            sign_changes = np.sum(np.diff(np.sign(psi[np.abs(psi[:, n]) > 1e-8 * np.abs(psi[:, n]).max(), n])) != 0)
            assert sign_changes == n

    def test_eigenfunctions_are_unit_norm_in_physical_units(self, problem):
        dx, y = problem
        _, r = self._kappas(dx, y, 0.2)
        norms = np.trapezoid(r.eigenfunctions ** 2, dx=dx, axis=0) if hasattr(np, "trapezoid") \
            else np.trapz(r.eigenfunctions ** 2, dx=dx, axis=0)
        np.testing.assert_allclose(norms, 1.0, atol=1e-10)


class TestScalingLaw:
    """SCSA is exactly equivariant under y -> k*y, h -> sqrt(k)*h."""

    @pytest.mark.parametrize("k", [0.01, 0.5, 4.0, 250.0])
    @pytest.mark.parametrize("gmma", [0.5, 1.5])
    def test_amplitude_scaling(self, k, gmma):
        x = np.linspace(-10, 10, 200)
        y = 2 / np.cosh(x) ** 2 + 0.3 * np.exp(-((x - 4) ** 2))
        s = SCSA1D(gmma=gmma)
        a = s.reconstruct(y, h=0.4).reconstructed
        b = s.reconstruct(k * y, h=np.sqrt(k) * 0.4).reconstructed
        np.testing.assert_allclose(b, k * a, rtol=1e-8, atol=1e-8 * k)

    def test_negative_signals_are_handled_by_a_baseline_shift(self):
        x = np.linspace(-10, 10, 160)
        y = 2 / np.cosh(x) ** 2
        s = SCSA1D()
        shifted = s.reconstruct(y - 5.0, h=0.4).reconstructed
        np.testing.assert_allclose(shifted, s.reconstruct(y, h=0.4).reconstructed - 5.0, atol=1e-9)


# --------------------------------------------------------------------------- quadrature
class TestQuadrature:
    @pytest.mark.parametrize("n", list(range(2, 40)) + [100, 101])
    def test_simp_integral_matches_scipy(self, n, rng):
        y = rng.random((n, 3))
        np.testing.assert_allclose(simp_integral(y, 0.37), simpson(y, dx=0.37, axis=0), atol=1e-12)

    @pytest.mark.parametrize("n,power", [(21, 3), (41, 3), (20, 2), (40, 2)])
    def test_simp_integral_exact_on_low_degree_polynomials(self, n, power):
        x = np.linspace(0, 2, n)
        exact = 2 ** (power + 1) / (power + 1)
        assert simp_integral((x ** power)[:, None], x[1])[0] == pytest.approx(exact, rel=1e-12)

    def test_simp_integral_constant_and_single_sample(self):
        assert simp_integral(np.ones((50, 1)), 0.1)[0] == pytest.approx(4.9, rel=1e-12)
        assert simp_integral(np.array([[2.0]]), 0.5)[0] == pytest.approx(1.0)

    @pytest.mark.parametrize("method", ["scipy", "custom", "trapezoidal"])
    @pytest.mark.parametrize("dx", [1.0, 0.05])
    def test_normalised_eigenfunctions_have_unit_l2_norm(self, method, dx, rng):
        n = 401                                # odd -> Simpson's rule is exact-order
        t = np.arange(n) * dx
        V = np.stack([np.exp(-((t - t.mean()) / (n * dx / 12)) ** 2) * (1 + 0.1 * rng.random()),
                      np.exp(-((t - t.mean()) / (n * dx / 20)) ** 2)], axis=1)
        out = SCSABase().normalize_eigenfunctions(V, dx=dx, method=method)
        quad = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        np.testing.assert_allclose(quad(out ** 2, dx=dx, axis=0), 1.0, atol=2e-4)

    def test_unknown_normalisation_method_is_rejected(self):
        with pytest.raises(ValueError, match="trapezoidal"):
            SCSABase().normalize_eigenfunctions(np.eye(4), method="bogus")


# --------------------------------------------------------------------------- metrics
class TestMetrics:
    def test_values_against_closed_form(self):
        o = np.array([1.0, 2.0, 3.0, 4.0])
        r = np.array([1.5, 2.0, 2.5, 4.0])
        m = SCSABase.compute_metrics(o, r)
        mse = np.mean((o - r) ** 2)
        assert m["mse"] == pytest.approx(mse)
        assert m["rmse"] == pytest.approx(np.sqrt(mse))
        assert m["psnr"] == pytest.approx(20 * np.log10(4.0 / np.sqrt(mse)))
        assert m["snr"] == pytest.approx(10 * np.log10(np.mean(o ** 2) / mse))

    def test_perfect_reconstruction_gives_infinite_snr_and_psnr(self):
        o = np.linspace(1, 2, 10)
        m = SCSABase.compute_metrics(o, o.copy())
        assert m["mse"] == 0 and np.isinf(m["psnr"]) and np.isinf(m["snr"])

    def test_psnr_is_finite_and_positive_for_non_positive_reference(self):
        o = -np.linspace(1, 3, 20)
        m = SCSABase.compute_metrics(o, o + 0.01)
        assert np.isfinite(m["psnr"]) and m["psnr"] > 0

    def test_1d_metrics_use_the_callers_baseline(self):
        x = np.linspace(-10, 10, 200)
        y = -2 / np.cosh(x) ** 2                         # negative signal -> internal shift
        r = SCSA1D().reconstruct(y, h=0.3)
        assert r.metrics["mse"] == pytest.approx(np.mean((y - r.reconstructed) ** 2), rel=1e-10)

    def test_2d_metrics_use_the_callers_baseline(self, rng):
        im = rng.random((10, 10)) - 0.4
        r = SCSA2D(gmma=2.0).reconstruct(im, h=0.4)
        assert r.metrics["mse"] == pytest.approx(np.mean((im - r.reconstructed) ** 2), rel=1e-10)
