"""
Validate pyscsa against an exactly solvable problem and inspect C-SCSA.

1. Bound states of  -h^2 psi'' - A sech^2(x) psi = lambda psi  are known in
   closed form (Poschl-Teller): lambda_n = -h^2 (l - n)^2, l(l+1) = A/h^2.
   We compare them with the eigenvalues pyscsa computes, using a physical grid
   (sample spacing dx, so fe = 1/dx).
2. Semi-classical limits: h*N_h -> (1/pi) int sqrt(y) and the reconstruction
   error decreases with h.
3. C-SCSA: plot the cost curve before trusting the selected h.

Run:  python examples/scripts/validate_against_analytic.py [output.png]
"""
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import simpson

from pyscsa import SCSA1D

warnings.simplefilter("ignore")

# ---------------------------------------------------------------- 1. bound states
N, L, A, h = 512, 40.0, 2.0, 0.5
dx = L / N
x = (np.arange(N) - N // 2) * dx
y = A / np.cosh(x) ** 2

scsa = SCSA1D(gmma=0.5, fe=1.0 / dx)             # fe is the sampling frequency: spacing = 1/fe
result = scsa.reconstruct(y, h=h)
numerical = np.sort(result.eigenvalues[result.eigenvalues < 0])

ell = 0.5 * (-1 + np.sqrt(1 + 4 * A / h ** 2))
exact = np.sort([-h ** 2 * (ell - n) ** 2 for n in range(int(np.ceil(ell))) if ell - n > 0])

print("Poschl-Teller bound states (A=%.1f, h=%.2f)" % (A, h))
for n, (a, b) in enumerate(zip(numerical, exact)):
    print(f"  n={n}: numerical {a:+.6f}   exact {b:+.6f}   rel. error {abs(a - b) / abs(b):.1e}")

# ---------------------------------------------------------------- 2. semi-classical limits
target = simpson(np.sqrt(y), dx=dx) / np.pi
hs = np.array([0.4, 0.2, 0.1, 0.05])
errors, weyl = [], []
for hh in hs:
    r = scsa.reconstruct(y, h=hh)
    errors.append(np.linalg.norm(r.reconstructed - y) / np.linalg.norm(y))
    weyl.append(hh * r.num_eigenvalues / target)
print("\nSemi-classical limit (Weyl law: h*N_h / [(1/pi) int sqrt(y)] -> 1)")
for hh, e, w in zip(hs, errors, weyl):
    print(f"  h={hh:5.2f}  relative L2 error {e:.2e}   Weyl ratio {w:.3f}")

# ---------------------------------------------------------------- 3. C-SCSA diagnostics
rng = np.random.default_rng(0)
t = np.linspace(-10, 10, 256)
clean = 2 / np.cosh(t) ** 2
noisy = clean + 0.05 * rng.standard_normal(t.size)
filt = SCSA1D().filter_with_c_scsa(noisy)
print(f"\nC-SCSA: selected h = {filt.optimal_h:.4f}, estimated sigma = {filt.sigma_hat:.4f} (true 0.05)")
print(f"  RMSE noisy -> filtered: {np.sqrt(np.mean((noisy - clean) ** 2)):.4f} -> "
      f"{np.sqrt(np.mean((filt.reconstructed - clean) ** 2)):.4f}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(x, y, "k", label="y = A sech$^2$")
ax[0].plot(x, result.reconstructed, "r--", label=f"SCSA, h={h}")
ax[0].set(title="Reconstruction", xlabel="x"); ax[0].legend(); ax[0].set_xlim(-8, 8)
ax[1].loglog(hs, errors, "o-"); ax[1].set(title="Error vs h (should decrease)", xlabel="h", ylabel="rel. L2 error")
ax[2].semilogx(filt.h_values, filt.costs); ax[2].axvline(filt.optimal_h, color="r", ls=":")
ax[2].set(title="C-SCSA cost: check for an interior minimum", xlabel="h", ylabel="cost")
fig.tight_layout()
out = sys.argv[1] if len(sys.argv) > 1 else "validate_against_analytic.png"
fig.savefig(out, dpi=120)
print("\nfigure written to", out)
