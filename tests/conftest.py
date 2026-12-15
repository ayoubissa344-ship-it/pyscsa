"""Shared pytest configuration for the pyscsa test-suite."""
import matplotlib

matplotlib.use("Agg")          # headless: no display needed for plotting tests

import numpy as np
import pytest


@pytest.fixture
def rng():
    """Deterministic random generator (a fresh one per test)."""
    return np.random.default_rng(12345)
