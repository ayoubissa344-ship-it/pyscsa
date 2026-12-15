# Theoretical Background

## Overview

Semi-Classical Signal Analysis (SCSA) is a signal processing method inspired by quantum mechanics that interprets signals as potentials of a Schrödinger operator. Unlike Fourier or wavelet transforms with fixed bases, SCSA generates **signal-dependent** basis functions through eigenvalue decomposition.

## Mathematical Foundation

### The Schrödinger Operator

For a 1D signal \(y(x) \geq 0\), SCSA constructs:

\[
H_h(y)\psi = -h^2 \frac{d^2\psi}{dx^2} - y(x)\psi = \lambda\psi
\]

where:

- \(h > 0\): semi-classical parameter
- \(y(x)\): signal as potential
- \(\lambda\): eigenvalues
- \(\psi\): eigenfunctions in \(H^2(\mathbb{R})\)

### Signal Requirements

The theory assumes the Faddeev class below. In practice the library accepts any finite signal: a signal with negative samples is shifted by its minimum before the decomposition and the shift is added back to the reconstruction (metrics are always computed against your original signal).

\[
y \in \mathcal{B} = \{y \in L^1_1(\mathbb{R}), \, y(x) \geq 0, \, \frac{\partial^m y}{\partial x^m} \in L^1(\mathbb{R}), \, m = 1, 2\}
\]

### Reconstruction Formula

\[
y_h(x) = 4h \sum_{n=1}^{N_h} \kappa_{nh} \psi_{nh}^2(x)
\]

where \(\lambda_{nh} = -\kappa_{nh}^2\) are negative eigenvalues with \(\kappa_{1h} > \kappa_{2h} > \cdots\).

This is the case \(\gamma = 1/2\) of the general formula implemented by the library:

\[
y_{h,\gamma}(x) = \left( \frac{h}{L_\gamma^{cl}} \sum_{n=1}^{N_h} \kappa_{nh}^{2\gamma}\, \psi_{nh}^2(x) \right)^{\frac{2}{1+2\gamma}},
\qquad
L_\gamma^{cl} = \frac{1}{2\sqrt{\pi}} \frac{\Gamma(\gamma+1)}{\Gamma(\gamma+3/2)}
\]

(for \(\gamma = 1/2\): \(L^{cl} = 1/4\), exponent \(1\), recovering \(4h\sum\kappa\psi^2\)). The eigenfunctions are
normalised so that \(\int \psi_{nh}^2\,dx = 1\) in physical units (sample spacing \(1/f_e\)).

## Semi-Classical Properties

### Convergence

As \(h \to 0\):

1. \(N_h\) increases
2. \(y_h \to y\)
3. Asymptotic: \(\lim_{h \to 0} h N_h = \frac{1}{\pi} \int_{-\infty}^{+\infty} \sqrt{y(x)} dx\)

### Eigenvalue Distribution

Eigenvalues accumulate at regular signal values, providing adaptive frequency-like decomposition based on signal structure rather than fixed sinusoids.

### Momentum Conservation

\[
\lim_{h \to 0} h \sum_{n=1}^{N_h} \kappa_{nh} = \frac{1}{4} \int_{-\infty}^{+\infty} y(x) dx
\]

\[
\lim_{h \to 0} h \sum_{n=1}^{N_h} \kappa_{nh}^3 = \frac{3}{16} \int_{-\infty}^{+\infty} y^2(x) dx
\]

## Key Parameters

### Parameter h

**Small h** (\(h \to 0\)):
- More eigenvalues
- Better approximation
- May include noise
- Higher cost

**Large h**:
- Fewer eigenvalues
- Smoother result
- Better noise suppression
- Risk of over-smoothing

**Units**: SCSA is exactly equivariant under \(y \to ky,\; h \to \sqrt{k}\,h\), and \(h\) is expressed in units of the sample spacing, so there is no universal range of \(h\). Choose it relative to your amplitude and sampling (or use C-SCSA) and always check \(N_h\).

### Parameter γ

\(\gamma > 0\) is the exponent of the Riesz mean in the reconstruction formula (it is **not** \(1/h^2\)). \(\gamma = 1/2\) is the classical SCSA. The reconstruction converges to \(y\) as \(h \to 0\) for every \(\gamma > 0\) (verified numerically in `tests/test_math_correctness.py`), but the rate depends on \(\gamma\): in our experiments \(\gamma = 1/2\) converged fastest for smooth pulses. Statements about which \(\gamma\) is best for noise suppression are empirical and signal dependent.

### C-SCSA Automatic Selection

\(h\) is chosen from the noisy signal alone. On the amplitude-normalised signal \(y_n = y/\mathrm{ptp}(y)\):

\[
\mathrm{cost}(h) = \frac{\|y_n - y_h\|_2^2}{n\,\hat\sigma^2} + w\,\frac{\mathcal{K}(y_h)}{\mathcal{K}(y_n)},
\qquad
\mathcal{K}(v) = \sum_t \frac{|v''_t|}{(1 + v_t'^2)^{3/2}},
\qquad
\hat\sigma = \frac{\mathrm{std}(\Delta y_n)}{\sqrt 2}
\]

with weight `curvature_weight` \(=w\). Both terms are dimensionless. The cost must show an interior minimum: **plot `result.costs` against `result.h_values`** before trusting `optimal_h`. See the docstring of `SCSA1D.filter_with_c_scsa` for calibration advice.

## Eigenfunction Characteristics

1. **Ordering**: Lower-order capture main features
2. **Oscillations**: \(n\)-th has \(n-1\) zeros
3. **Localization**: Concentrate around peaks
4. **Adaptivity**: Adjust to signal structure

## 2D Extension

For images, separation of variables:

\[
\mathcal{L}_{2D} = -h^2 \left(\frac{\partial^2}{\partial x^2} + \frac{\partial^2}{\partial y^2}\right) - y(x_1,x_2)
\]

Solved via:
1. 1D SCSA along rows
2. 1D SCSA along columns
3. Combine results

### Windowed Processing

For large images:
1. Divide into overlapping windows
2. Apply SCSA per window
3. Blend with weighted averaging

## Comparison

| Method | Basis | Best For |
|--------|-------|----------|
| **Fourier** | Fixed sinusoids | Periodic signals |
| **Wavelets** | Pre-selected | Multi-scale analysis |
| **SCSA** | Signal-dependent | Pulses, transients |

## Advantages

1. Adaptive basis functions
2. Excellent peak preservation
3. Physical interpretation
4. Automatic optimization
5. Robust to various noise types

## Limitations

1. \(O(N^3)\) computational cost
2. Parameter sensitivity
3. Negative samples are handled by a baseline shift (the theory assumes \(y \geq 0\))
4. Boundary effects

## Practical Guidelines

The ranges previously listed here were not backed by any experiment and ignored the dependence on amplitude and sampling, so they were removed. Instead:

1. Start with \(\gamma = 1/2\) and use `filter_with_c_scsa()`; inspect `costs` vs `h_values`.
2. Verify your setup on a problem with a known answer (`examples/scripts/validate_against_analytic.py`).
3. See [Numerical Methods & Validation](numerics.md) for the discretisation, sampling-frequency convention and tested guarantees.

## References

- Laleg-Kirati et al. (2013): "Semi-classical signal analysis"
- Li & Laleg-Kirati (2019): "Signal denoising based on Schrödinger operator"
- Helffer & Robert (1990): "Riesz means and semi-classical limits"
- Deift & Trubowitz (1979): "Inverse scattering on the line"
