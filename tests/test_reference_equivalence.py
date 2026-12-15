"""
The optimised library must reproduce slow, independent reference implementations
(see ``_reference.py``) to near machine precision. These tests are what makes
performance refactors safe.
"""
import numpy as np
import pytest

from pyscsa import SCSA1D, SCSA2D
from _reference import reference_scsa_1d, reference_scsa_2d


def _signal(n, rng, noise=0.02):
    x = np.linspace(-10, 10, n)
    return 2 / np.cosh(x) ** 2 + 0.5 * np.exp(-((x - 4) ** 2)) + noise * rng.standard_normal(n)


class TestSCSA1DAgainstReference:
    @pytest.mark.parametrize("n", [32, 33, 64, 65, 128])
    @pytest.mark.parametrize("gmma", [0.5, 1.0, 2.0])
    @pytest.mark.parametrize("h", [0.3, 0.8])
    def test_matches_reference(self, n, gmma, h, rng):
        y = _signal(n, rng)
        got = SCSA1D(gmma=gmma).reconstruct(y, h=h).reconstructed
        want = reference_scsa_1d(y, h, gmma=gmma)
        np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-8)

    @pytest.mark.parametrize("fe", [0.5, 2.0, 10.0])
    def test_sampling_frequency_matches_reference(self, fe, rng):
        y = _signal(96, rng)
        h = 0.5 / fe
        got = SCSA1D(fe=fe).reconstruct(y, h=h).reconstructed
        np.testing.assert_allclose(got, reference_scsa_1d(y, h, fe=fe), rtol=1e-8, atol=1e-8)

    def test_nonzero_lambda_matches_reference(self, rng):
        y = _signal(64, rng)
        got = SCSA1D().reconstruct(y, h=0.5, lambda_g=-0.05).reconstructed
        np.testing.assert_allclose(got, reference_scsa_1d(y, 0.5, lambda_g=-0.05), rtol=1e-8, atol=1e-8)

    def test_negative_signal_matches_reference(self, rng):
        y = _signal(64, rng) - 1.0
        got = SCSA1D().reconstruct(y, h=0.4).reconstructed
        np.testing.assert_allclose(got, reference_scsa_1d(y, 0.4), rtol=1e-8, atol=1e-8)

    def test_c_scsa_inner_loop_equals_public_reconstruct(self, rng):
        """The lean search path must give exactly what reconstruct() gives."""
        s = SCSA1D()
        y = _signal(80, rng) - 0.3
        for h in (0.2, 0.5, 1.0):
            np.testing.assert_allclose(s._reconstruct_values(y, h), s.reconstruct(y, h=h).reconstructed,
                                       rtol=1e-12, atol=1e-12)


class TestSCSA2DAgainstReference:
    @pytest.mark.parametrize("shape", [(8, 8), (7, 9), (9, 7), (10, 6)])
    @pytest.mark.parametrize("gmma", [1.0, 2.0])
    def test_matches_reference(self, shape, gmma, rng):
        im = 0.2 + rng.random(shape)
        got = SCSA2D(gmma=gmma).reconstruct(im, h=0.5).reconstructed
        np.testing.assert_allclose(got, reference_scsa_2d(im, 0.5, gmma=gmma), rtol=1e-7, atol=1e-8)

    def test_negative_image_matches_reference(self, rng):
        im = rng.random((8, 8)) - 0.4
        got = SCSA2D(gmma=2.0).reconstruct(im, h=0.4).reconstructed
        np.testing.assert_allclose(got, reference_scsa_2d(im, 0.4), rtol=1e-7, atol=1e-8)

    def test_nonzero_lambda_matches_reference(self, rng):
        im = 0.2 + rng.random((8, 8))
        got = SCSA2D(gmma=2.0).reconstruct(im, h=0.5, lambda_g=0.05).reconstructed
        np.testing.assert_allclose(got, reference_scsa_2d(im, 0.5, lambda_g=0.05), rtol=1e-7, atol=1e-8)
        assert np.all(np.isfinite(got))

    def test_windowed_equals_per_window_reference(self, rng):
        im = 0.2 + rng.random((12, 12))
        ws, stride = 6, 3
        got = SCSA2D(gmma=2.0).reconstruct_windowed(im, h=0.5, window_size=ws, stride=stride)
        acc, wt = np.zeros_like(im), np.zeros_like(im)
        for i in range(0, 12 - ws + 1, stride):
            for j in range(0, 12 - ws + 1, stride):
                acc[i:i + ws, j:j + ws] += reference_scsa_2d(im[i:i + ws, j:j + ws], 0.5)
                wt[i:i + ws, j:j + ws] += 1
        np.testing.assert_allclose(got, acc / wt, rtol=1e-7, atol=1e-8)

    def test_result_object_exposes_consistent_spectra(self, rng):
        im = 0.2 + rng.random((9, 11))
        r = SCSA2D(gmma=2.0).reconstruct(im, h=0.5)
        kappa, rho = r.eigenvalues
        phi_i, phi_j = r.eigenfunctions
        assert len(kappa) == 9 and len(rho) == 11
        assert r.num_eigenvalues == sum(len(k) for k in kappa) + sum(len(k) for k in rho)
        assert len(r.kappas) == sum(len(k) for k in kappa)
        for i in range(9):
            assert phi_i[i].shape == (11, len(kappa[i]))
        for j in range(11):
            assert phi_j[j].shape == (9, len(rho[j]))
        assert all(np.all(k < 0) for k in kappa if len(k))
