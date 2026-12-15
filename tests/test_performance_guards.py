"""
Deterministic performance guards.

Wall-clock thresholds make flaky tests, so these assert the *structural* reasons
the code is fast (operators are built once, the C-SCSA search uses the lean path,
windows are batched) and keep a single, very generous timing check marked slow.
"""
import time
from unittest import mock

import numpy as np
import pytest

from pyscsa import SCSA1D, SCSA2D


def _signal(n=128):
    x = np.linspace(-10, 10, n)
    return 2 / np.cosh(x) ** 2 + 0.02 * np.random.default_rng(0).standard_normal(n)


def test_delta_matrix_is_built_once_per_size():
    s = SCSA1D()
    orig = SCSA1D._create_delta_matrix
    calls = []

    def spy(self, n, fe=1.0):
        calls.append((n, fe))
        return orig(self, n, fe)

    with mock.patch.object(SCSA1D, "_create_delta_matrix", spy):
        y = _signal()
        for h in (0.3, 0.5, 0.9, 1.5):
            s.reconstruct(y, h=h)
        assert calls == [(128, 1.0)]
        s.reconstruct(_signal(64), h=0.5)
        assert calls == [(128, 1.0), (64, 1.0)]


def test_cache_is_keyed_on_sampling_frequency():
    s = SCSA1D(fe=1.0)
    d1 = s._delta_matrix(32)
    s.fe = 2.0
    d2 = s._delta_matrix(32)
    np.testing.assert_allclose(d2, 4.0 * d1)


def test_cached_matrix_is_read_only_and_reconstruct_does_not_corrupt_it():
    s = SCSA1D()
    D = s._delta_matrix(64)
    snapshot = D.copy()
    s.reconstruct(_signal(64), h=0.4)
    np.testing.assert_array_equal(s._delta_matrix(64), snapshot)
    with pytest.raises(ValueError):
        D[0, 0] = 1.0


def test_cache_is_bounded():
    s = SCSA1D()
    for n in range(10, 40):
        s._delta_matrix(n)
    assert len(s._delta_cache) <= 8


def test_c_scsa_search_does_one_eigendecomposition_per_grid_point_plus_the_final_one():
    s = SCSA1D()
    real_eigh = np.linalg.eigh
    count = []

    def spy(a, *args, **kw):
        count.append(1)
        return real_eigh(a, *args, **kw)

    with mock.patch.object(np.linalg, "eigh", spy):
        s.filter_with_c_scsa(_signal(), n_h=10)
    assert len(count) == 10 + 1


def test_2d_reconstruction_uses_batched_eigensolver_calls():
    real_eigh = np.linalg.eigh
    count = []

    def spy(a, *args, **kw):
        count.append(np.shape(a))
        return real_eigh(a, *args, **kw)

    im = 0.2 + np.random.default_rng(0).random((24, 24))
    with mock.patch.object(np.linalg, "eigh", spy):
        SCSA2D(gmma=2.0).reconstruct(im, h=0.5)
    assert len(count) <= 2                      # one batched call for rows, one for columns
    assert count[0] == (24, 24, 24)


def test_windowed_processing_is_batched_across_windows():
    real_eigh = np.linalg.eigh
    count = []

    def spy(a, *args, **kw):
        count.append(np.shape(a)[0])
        return real_eigh(a, *args, **kw)

    im = 0.2 + np.random.default_rng(0).random((40, 40))
    with mock.patch.object(np.linalg, "eigh", spy):
        SCSA2D(gmma=2.0).reconstruct_windowed(im, h=0.5, window_size=8, stride=4)
    n_windows = ((40 - 8) // 4 + 1) ** 2
    assert len(count) < n_windows              # far fewer solver calls than windows


@pytest.mark.slow
def test_windowed_reconstruction_has_generous_runtime_bound():
    """Upstream 1.1.2 needed ~3 s for this case; the batched solver needs ~0.1 s."""
    im = 0.2 + np.random.default_rng(0).random((64, 64))
    SCSA2D(gmma=2.0).reconstruct_windowed(im, h=0.5, window_size=8, stride=2)      # warm-up
    t0 = time.perf_counter()
    SCSA2D(gmma=2.0).reconstruct_windowed(im, h=0.5, window_size=8, stride=2)
    assert time.perf_counter() - t0 < 1.5
