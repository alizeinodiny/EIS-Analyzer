"""
Distribution of Relaxation Times (DRT) analysis.

Backward-compatible front-end for the comprehensive implementation in
:mod:`eis.drt_tools`.  The impedance is modelled as

    Z(f) = R∞ + j·ω·L₀ + ∫ γ(log τ) / (1 + j·2π·f·τ) d(log τ)

and γ(log τ) is recovered by Tikhonov (ridge) regression on a radial-basis-
function (RBF) or piecewise-linear (PWL) discretisation.  The regularisation
parameter λ is chosen by the L-curve, (modified) generalised cross-validation,
k-fold cross-validation, or set by the user.

See :mod:`eis.drt_tools` for the full API (peak analysis, generalised DRT,
Bayesian credible intervals, Bayesian Hilbert-transform data-quality scores,
and report generation).
"""

from __future__ import annotations

from .drt_tools import (  # noqa: F401
    RBF_TYPES, DATA_USE_MODES, INDUCTANCE_MODES, LAMBDA_METHODS,
    DRTResult, rbf_function, design_matrix, select_lambda, lcurve_corner,
    peak_analysis, PeakResult, bayesian_ci, bht_quality,
    BHTResult, drt_report_text, drt_report_sections,
)
from .drt_tools import compute_drt as _compute_drt

__all__ = [
    "compute_drt", "DRTResult", "lcurve_corner",
    "RBF_TYPES", "DATA_USE_MODES", "INDUCTANCE_MODES", "LAMBDA_METHODS",
    "rbf_function", "design_matrix", "select_lambda",
    "peak_analysis", "PeakResult",
    "bayesian_ci", "bht_quality", "BHTResult",
    "drt_report_text", "drt_report_sections",
]


def compute_drt(frequency, Z, n_tau=80, r_inf=None, lam=None,
                lambda_range=(1e-6, 1e2), n_lambda=40, derivative_order=2,
                nonneg=False, peak_height_frac=0.1, peak_prominence=0.02,
                rbf="Gaussian", shape=0.5, data_use="Combined Re-Im",
                inductance="Fitting w/o Inductance", deriv_order=None,
                lambda_method=None, fine=6, **kwargs):
    """
    Compute the DRT of an impedance spectrum.

    Accepts both the legacy signature (``lam``, ``derivative_order``,
    ``nonneg``, ``n_tau``, ``r_inf``) and the full DRTtools-style signature
    (``rbf``, ``shape``, ``data_use``, ``inductance``, ``lambda_method``,
    ``deriv_order``).  When ``lam`` is ``None`` the regularisation parameter
    is chosen automatically (generalised cross-validation by default).

    Returns a :class:`DRTResult` (see :mod:`eis.drt_tools`).
    """
    order = derivative_order if deriv_order is None else deriv_order
    method = lambda_method
    if method is None:
        method = "Custom" if lam is not None else "GCV"
    return _compute_drt(
        frequency, Z, rbf=rbf, shape=shape, data_use=data_use,
        inductance=inductance, deriv_order=order, lambda_method=method,
        lam=lam, n_tau=n_tau, fine=fine, nonneg=nonneg,
        peak_height_frac=peak_height_frac, peak_prominence=peak_prominence,
        **kwargs)
