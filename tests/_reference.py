"""
Slow, deliberately naive reference implementations used as test oracles.

They share no code with ``pyscsa.core``: the second-derivative operator comes
from an FFT (exact spectral differentiation), eigenproblems from scipy, and the
2D synthesis is the literal quadruple sum. If the optimised library and these
references agree, the optimisation did not change the mathematics.
"""
import numpy as np
from scipy.integrate import simpson
from scipy.linalg import eigh
from scipy.special import gamma as gamma_fn


def spectral_second_derivative_matrix(n):
    """Exact periodic d^2/dk^2 on n samples, with respect to the sample index."""
    k = np.fft.fftfreq(n, d=1.0 / n)
    if n % 2 == 0:
        k[n // 2] = n // 2               # real-valued operator at the Nyquist mode
    F = np.fft.fft(np.eye(n), axis=0)
    D = np.real(np.fft.ifft(-(k[:, None] ** 2) * F, axis=0))
    return D * (2 * np.pi / n) ** 2


def poschl_teller_eigenvalues(h, A):
    """Bound states of -h^2 psi'' - A sech^2(x) psi = lambda psi (ascending)."""
    ell = 0.5 * (-1 + np.sqrt(1 + 4 * A / h ** 2))
    return np.sort([-h ** 2 * (ell - n) ** 2 for n in range(int(np.ceil(ell))) if ell - n > 0])


def reference_scsa_1d(signal, h, gmma=0.5, fe=1.0, lambda_g=0.0):
    """Textbook 1D SCSA reconstruction (dense, trapezoid-normalised eigenfunctions)."""
    y = np.asarray(signal, dtype=float).ravel()
    shift = y.min() if y.min() < 0 else 0.0
    yp = y - shift
    n = y.size
    D = spectral_second_derivative_matrix(n) * fe ** 2     # spacing dx = 1/fe
    lam, V = np.linalg.eigh(-(h ** 2) * D - np.diag(yp))
    sel = lam < lambda_g
    if not sel.any():
        return y.copy()
    lam, V = lam[sel], V[:, sel]
    dx = 1.0 / fe
    V = V / np.sqrt(np.trapezoid(V ** 2, dx=dx, axis=0) if hasattr(np, "trapezoid")
                    else np.trapz(V ** 2, dx=dx, axis=0))
    l_cl = (1 / (2 * np.sqrt(np.pi))) * gamma_fn(gmma + 1) / gamma_fn(gmma + 1.5)
    s = (V ** 2) @ ((lambda_g - lam) ** gmma)
    return -lambda_g + ((h / l_cl) * s) ** (2 / (1 + 2 * gmma)) + shift


def reference_scsa_2d(image, h, gmma=2.0, lambda_g=0.0):
    """Literal separation-of-variables SCSA (quadruple loop), small images only."""
    img = np.array(image, dtype=float)
    shift = img.min() if np.any(img < 0) else 0.0
    img = img - shift
    I, J = img.shape

    def spectrum(line):
        M = line.size
        A = -(h ** 2) * spectral_second_derivative_matrix(M) - np.diag(0.5 * line)
        ev, V = eigh(A)
        m = ev < lambda_g
        ev, V = ev[m], V[:, m]
        if ev.size:
            V = V / np.sqrt(np.abs(simpson(V ** 2, dx=1.0, axis=0)))
        return ev, V

    rows = [spectrum(img[i, :]) for i in range(I)]
    cols = [spectrum(img[:, j]) for j in range(J)]
    out = np.zeros((I, J))
    for i in range(I):
        for j in range(J):
            for n, kn in enumerate(rows[i][0]):
                for m, rm in enumerate(cols[j][0]):
                    gap = lambda_g - (kn + rm)
                    if gap > 0:
                        out[i, j] += gap ** gmma * rows[i][1][j, n] ** 2 * cols[j][1][i, m] ** 2
    l2 = 1 / (4 * np.pi) * gamma_fn(gmma + 1) / gamma_fn(gmma + 2)
    return -lambda_g + ((h ** 2 / l2) * out) ** (1 / (1 + gmma)) + shift
