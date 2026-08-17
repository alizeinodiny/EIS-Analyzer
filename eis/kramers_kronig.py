"""
Linear Kramers-Kronig validation using the Voigt "measurement model".

A series of M parallel RC elements with logarithmically spaced time constants
is regressed (linearly, in the complex plane) onto the data.  Because the Voigt
circuit is Kramers-Kronig compliant by construction, the quality of the fit
measures how consistent the data are with the KK relations: a compliant
spectrum is reproduced to within the noise, whereas artefacts (offset in the
imaginary part, drift, non-stationarity) leave large relative residuals.

The time-constant grid extends beyond the measured frequency window so that
power-law tails (e.g. Warburg, CPE) are captured.  Resistances are left
unconstrained: negative values are a benign signature of distributed relaxation
rather than an error.

Reference: B. A. Boukamp, J. Electrochem. Soc. 142, 1885 (1995);
Schönleber, Ivers-Tiffée, Electrochim. Acta 165 (2015).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["kramers_kronig_test", "KKResult"]


@dataclass
class KKResult:
    """Results of the Kramers-Kronig test."""
    n_rc: int
    tau: np.ndarray           # time constants
    R: np.ndarray             # resistances (R0 first, then per RC)
    Z_model: np.ndarray
    residuals: np.ndarray     # complex residuals (Z_data - Z_model)
    rel_real: np.ndarray      # |ΔZ'| / |Z|  (%)
    rel_imag: np.ndarray      # |ΔZ''| / |Z| (%)
    chi2: float
    rms: float                # relative RMS in %
    threshold: float          # the threshold used for the pass/fail flag
    passed: bool              # heuristic pass/fail

    def summary_lines(self) -> list:
        verdict = "VALID (compliant)" if self.passed else "INVALID (non-compliant)"
        return [
            "Kramers-Kronig (Voigt) test",
            f"Result          : {verdict}",
            f"RC elements     : {self.n_rc}",
            f"chi^2           : {self.chi2:.6g}",
            f"RMS residual    : {self.rms:.3f} %   (threshold {self.threshold:.3f} %)",
            f"max |ΔZ'|/|Z|   : {np.max(self.rel_real):.3f} %",
            f"max |ΔZ''|/|Z|  : {np.max(self.rel_imag):.3f} %",
            f"KK compliant    : {'yes' if self.passed else 'NO'}",
        ]


def kramers_kronig_test(frequency, Z, n_per_decade=5, decades_extend=1.5,
                        tau_range=None, threshold_pct=2.0):
    """
    Perform the linear Kramers-Kronig (Voigt measurement model) test.

    Parameters
    ----------
    frequency : array_like
        Frequency in Hz.
    Z : array_like
        Complex impedance.
    n_per_decade : int
        Number of RC time constants per frequency decade.
    decades_extend : float
        How many decades the τ grid extends beyond the measured window on
        each side.
    tau_range : (tau_min, tau_max), optional
        Explicit time-constant range (overrides the automatic choice).
    threshold_pct : float
        RMS relative residual (%) above which the data are flagged
        non-compliant.

    Returns
    -------
    KKResult
    """
    f = np.asarray(frequency, dtype=float)
    Z = np.asarray(Z, dtype=complex)
    omega = 2.0 * np.pi * f
    n = len(f)

    if tau_range is None:
        tau_min = 1.0 / omega.max() / 10.0 ** decades_extend
        tau_max = 1.0 / omega.min() * 10.0 ** decades_extend
    else:
        tau_min, tau_max = tau_range

    n_rc = max(int(round(np.log10(tau_max / tau_min) * n_per_decade)), 2)
    n_rc = min(n_rc, max(n // 2 - 1, 2))   # keep the test statistically meaningful

    tau = np.logspace(np.log10(tau_min), np.log10(tau_max), n_rc)

    # complex design matrix:  Z = R0 + Σ R_k / (1 + j ω τ_k)
    A = 1.0 / (1.0 + 1j * np.outer(omega, tau))     # (n, n_rc)

    # stack real and imaginary into one real least-squares problem
    X = np.hstack([np.ones((n, 1)), A.real])
    Xi = np.hstack([np.zeros((n, 1)), A.imag])
    Xfull = np.vstack([X, Xi])                      # (2n, n_rc+1)
    y = np.concatenate([Z.real, Z.imag])

    x, *_ = np.linalg.lstsq(Xfull, y, rcond=None)
    R0 = x[0]
    Rk = x[1:]

    Zm = np.full_like(Z, R0 + 0j)
    Zm = Zm + A @ Rk

    resid = Z - Zm
    mag = np.abs(Z)
    rel_real = 100.0 * np.abs(resid.real) / mag
    rel_imag = 100.0 * np.abs(resid.imag) / mag

    chi2 = float(np.sum((resid.real / mag) ** 2 + (resid.imag / mag) ** 2))
    rms = float(np.sqrt(np.mean((resid.real / mag) ** 2 +
                                (resid.imag / mag) ** 2)) * 100.0)
    passed = bool(rms < threshold_pct)

    return KKResult(
        n_rc=n_rc, tau=tau, R=np.concatenate([[R0], Rk]),
        Z_model=Zm, residuals=resid,
        rel_real=rel_real, rel_imag=rel_imag,
        chi2=chi2, rms=rms, threshold=threshold_pct, passed=passed,
    )
