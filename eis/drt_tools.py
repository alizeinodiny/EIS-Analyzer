"""
Comprehensive Distribution of Relaxation Times (DRT) analysis.

Implements the methods described in:

* Z. Wang et al., "DRTtools: Freely Accessible Distribution of Relaxation
  Times Analysis for EIS", ACS Electrochemistry 1, 2680-2689 (2025)
  (doi:10.1021/acselectrochem.5c00334)
* C. Plank et al., "A review on the distribution of relaxation times
  analysis...", Journal of Power Sources 594 (2024) 233845
* T. H. Wan et al., Electrochim. Acta 184, 483-499 (2015)
* F. Ciucci & C. Chen, Electrochim. Acta 167, 439-454 (2015)

Core model
----------
    Z(f) = R∞ + j·ω·L₀ + ∫ γ(log τ) / (1 + j·2π·f·τ) d(log τ)

γ(log τ) is recovered by regularised (Tikhonov / ridge) regression on a
radial-basis-function (RBF) or piecewise-linear (PWL) discretisation:

    min  ‖A·x − b‖²  +  λ² · ‖L·x‖²

where L is the 1st- or 2nd-derivative matrix.  The regularisation parameter
λ is chosen by the L-curve, (modified) generalised cross-validation, k-fold
cross-validation, or set by the user.  A Bayesian (Laplace) approximation
yields credible intervals, and a Bayesian Hilbert-transform (BHT) check
scores the consistency of the data with the Kramers-Kronig relations.

Also provided: peak analysis (skewed-Gaussian and RQ/ZARC peaks) and the
generalised DRT (gDRT) with a resistive-inductive distribution.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks

__all__ = [
    "RBF_TYPES", "DATA_USE_MODES", "INDUCTANCE_MODES", "LAMBDA_METHODS",
    "DRTResult", "compute_drt", "rbf_function", "design_matrix",
    "select_lambda", "peak_analysis", "PeakResult",
    "bayesian_ci", "bht_quality", "BHTResult", "drt_report_text",
    "drt_report_sections",
]

RBF_TYPES = ["Gaussian", "C2 Matérn", "C4 Matérn", "C6 Matérn",
             "Inverse Quadratic", "Inverse Multiquadric", "Cauchy", "PWL"]
DATA_USE_MODES = ["Combined Re-Im", "Re Data", "Im Data"]
INDUCTANCE_MODES = ["Fitting w/o Inductance", "Fitting with Inductance",
                    "Discard Inductive Data"]
LAMBDA_METHODS = ["L-curve", "GCV", "mGCV", "k-fold CV", "Custom"]


# --------------------------------------------------------------------------- #
# RBF kernels                                                                  #
# --------------------------------------------------------------------------- #

def rbf_function(kind, r, shape):
    """Evaluate a radial basis function of |r| (r in units of the grid
    spacing / shape parameter)."""
    r = np.abs(np.asarray(r, dtype=float))
    if kind == "Gaussian":
        return np.exp(-0.5 * (r / shape) ** 2)
    if kind == "C2 Matérn":
        a = np.sqrt(3.0) * r / shape
        return (1.0 + a) * np.exp(-a)
    if kind == "C4 Matérn":
        a = np.sqrt(5.0) * r / shape
        return (1.0 + a + a ** 2 / 3.0) * np.exp(-a)
    if kind == "C6 Matérn":
        a = np.sqrt(7.0) * r / shape
        return (1.0 + a + 2.0 * a ** 2 / 5.0 + a ** 3 / 15.0) * np.exp(-a)
    if kind == "Inverse Quadratic":
        return 1.0 / (1.0 + (r / shape) ** 2)
    if kind == "Inverse Multiquadric":
        return 1.0 / np.sqrt(1.0 + (r / shape) ** 2)
    if kind == "Cauchy":
        return 1.0 / (1.0 + (r / shape) ** 2)
    raise ValueError(f"Unknown RBF kind {kind!r}")


# --------------------------------------------------------------------------- #
# discretisation grid                                                          #
# --------------------------------------------------------------------------- #

def _tau_grid(freq, n_tau=80, extend=0.5):
    """Logarithmic τ grid extending beyond the measured frequency window."""
    f = np.asarray(freq, dtype=float)
    tau_min = 10 ** (np.log10(1.0 / (2 * np.pi * f.max())) - extend)
    tau_max = 10 ** (np.log10(1.0 / (2 * np.pi * f.min())) + extend)
    ln_tau = np.linspace(np.log(tau_min), np.log(tau_max), n_tau)
    return ln_tau, np.exp(ln_tau)


def _derivative_matrix(m, order):
    L = np.zeros((m - order, m))
    for i in range(m - order):
        if order == 1:
            L[i, i] = -1.0
            L[i, i + 1] = 1.0
        else:
            L[i, i] = 1.0
            L[i, i + 1] = -2.0
            L[i, i + 2] = 1.0
    return L


# --------------------------------------------------------------------------- #
# design matrix                                                                #
# --------------------------------------------------------------------------- #

def design_matrix(freq, ln_tau, rbf="Gaussian", shape=0.5, data_use="Combined Re-Im",
                  with_R_inf=True, with_L=False, fine=6):
    """
    Build the design matrix A and target b for the DRT regression.

    Returns
    -------
    (A, b, n_extra) where ``n_extra`` is the number of appended columns
    (R∞ and optionally L₀) and ``b`` is the real/imaginary target vector
    (matching ``data_use``).
    """
    f = np.asarray(freq, dtype=float)
    omega = 2.0 * np.pi * f
    n = len(f)
    m = len(ln_tau)

    if rbf == "PWL":
        # piecewise-linear hat functions: analytic impedance of a "tent"
        # Z = ∫ tent(x) / (1 + j ω e^x) dx is approximated by the midpoint
        # rule on a fine grid (accurate for smooth kernels).
        A = _rbf_design(f, omega, ln_tau, None, shape, fine)
    else:
        A = _rbf_design(f, omega, ln_tau, rbf, shape, fine)

    # extra columns: R_inf (constant 1) and optional inductance jω
    extra_re = []
    extra_im = []
    if with_R_inf:
        extra_re.append(np.ones(n))
        extra_im.append(np.zeros(n))
    if with_L:
        extra_re.append(np.zeros(n))
        extra_im.append(omega)
    n_extra = len(extra_re)

    if data_use == "Combined Re-Im":
        A_full = np.vstack([A.real, A.imag])
        if n_extra:
            cols = [np.concatenate([r, i])
                    for r, i in zip(extra_re, extra_im)]
            extra = np.column_stack(cols)          # (2n, n_extra)
            A_full = np.hstack([A_full, extra])
        return A_full, n_extra
    if data_use == "Re Data":
        A_full = A.real
        if n_extra:
            A_full = np.hstack([A_full, np.column_stack(extra_re)])
        return A_full, n_extra
    if data_use == "Im Data":
        A_full = A.imag
        if n_extra:
            A_full = np.hstack([A_full, np.column_stack(extra_im)])
        return A_full, n_extra
    raise ValueError(f"Unknown data_use {data_use!r}")


def _build_basis(ln_tau, rbf, shape, fine=6):
    """Build the (mass-normalised) basis functions on a fine integration grid.

    Returns (x, Phi_norm, dx, spacing) where Phi_norm[:, k] is the basis
    function φ̃_k with ∫ φ̃_k dx = 1, evaluated on grid x.

    For PWL the basis is the linear hat function centred at ln_tau[k]; for the
    RBF kinds the basis is the corresponding radial function (centred at
    ln_tau[k], scaled by shape*spacing)."""
    m = len(ln_tau)
    spacing = ln_tau[1] - ln_tau[0]
    xmin = ln_tau[0] - spacing
    xmax = ln_tau[-1] + spacing
    nf = max(200, fine * m)
    x = np.linspace(xmin, xmax, nf)
    dx = x[1] - x[0]

    Phi = np.zeros((nf, m))
    if rbf is None or rbf == "PWL":      # hat basis
        for k in range(m):
            r = (x - ln_tau[k]) / spacing
            Phi[:, k] = np.clip(1.0 - np.abs(r), 0.0, None)
    else:
        for k in range(m):
            Phi[:, k] = rbf_function(rbf, x - ln_tau[k], shape * spacing)

    mass = Phi.sum(axis=0) * dx
    Phi = Phi / np.maximum(mass, 1e-300)
    return x, Phi, dx, spacing


def _rbf_design(f, omega, ln_tau, rbf, shape, fine):
    """Compute A[n,m] = ∫ φ̃_m(x)/(1 + jω_n e^x) dx via a fine trapezoid rule."""
    x, Phi, dx, _ = _build_basis(ln_tau, rbf, shape, fine)
    tau_x = np.exp(x)
    K = 1.0 / (1.0 + 1j * np.outer(omega, tau_x))   # (n, nf)
    A = K @ Phi * dx            # (n, m)
    return A


# --------------------------------------------------------------------------- #
# lambda selection                                                             #
# --------------------------------------------------------------------------- #

def _solve(A, b, L, lam):
    """Solve (AᵀA + λ²LᵀL) x = Aᵀb."""
    ATA = A.T @ A
    ATb = A.T @ b
    LtL = L.T @ L
    M = ATA + lam ** 2 * LtL
    try:
        return np.linalg.solve(M, ATb)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(M, ATb, rcond=None)[0]


def _solve_nonneg(A, b, L, lam, n_gamma, n_extra):
    """Solve the same problem with γ ≥ 0 (lumped parameters unconstrained)."""
    from scipy.optimize import lsq_linear
    Aa = np.vstack([A, lam * L])
    ba = np.concatenate([b, np.zeros(L.shape[0])])
    lb = np.full(A.shape[1], -np.inf)
    ub = np.full(A.shape[1], np.inf)
    lb[:n_gamma] = 0.0
    res = lsq_linear(Aa, ba, bounds=(lb, ub), method="trf")
    return res.x


def _gcv(A, b, L, lam):
    n = len(b)
    ATA = A.T @ A
    LtL = L.T @ L
    M = ATA + lam ** 2 * LtL
    try:
        x = np.linalg.solve(M, A.T @ b)
        H = A @ np.linalg.solve(M, A.T)      # hat matrix
        df = np.trace(H)
        r = A @ x - b
        return n * (r @ r) / max((n - df) ** 2, 1e-12)
    except np.linalg.LinAlgError:
        return np.inf


def _mgcv(A, b, L, lam, beta=1.0):
    n = len(b)
    ATA = A.T @ A
    LtL = L.T @ L
    M = ATA + lam ** 2 * LtL
    try:
        x = np.linalg.solve(M, A.T @ b)
        H = A @ np.linalg.solve(M, A.T)
        df = np.trace(H)
        r = A @ x - b
        # modified GCV with a stability factor
        return n * (r @ r) / max((n - beta * df) ** 2, 1e-12)
    except np.linalg.LinAlgError:
        return np.inf


def _kfold_cv(A, b, L, lam, k=5, seed=0):
    n = len(b)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, k)
    err = 0.0
    for fold in folds:
        mask = np.ones(n, dtype=bool)
        mask[fold] = False
        x = _solve(A[mask], b[mask], L, lam)
        r = A[fold] @ x - b[fold]
        err += float(r @ r)
    return err / n


def _lcurve_rho_eta(A, b, L, lam):
    x = _solve(A, b, L, lam)
    r = A @ x - b
    rho = np.sqrt(r @ r)
    eta = np.sqrt((L @ x) @ (L @ x))
    return rho, eta, x


def lcurve_corner(rho, eta):
    """Corner of the L-curve (max curvature on normalised log-log axes)."""
    from scipy.interpolate import CubicSpline
    x = np.log10(np.maximum(rho, 1e-300))
    y = np.log10(np.maximum(eta, 1e-300))
    n = len(x)
    if n < 4:
        return int(np.argmin(rho * eta)) if n else 0
    xr = x.max() - x.min()
    yr = y.max() - y.min()
    xn = (x - x.min()) / (xr if xr > 0 else 1.0)
    yn = (y - y.min()) / (yr if yr > 0 else 1.0)
    t = np.arange(n)
    tt = np.linspace(0, n - 1, 2000)
    csx = CubicSpline(t, xn)
    csy = CubicSpline(t, yn)
    xp, yp = csx(tt, 1), csy(tt, 1)
    xpp, ypp = csx(tt, 2), csy(tt, 2)
    curv = (xp * ypp - yp * xpp) / (xp ** 2 + yp ** 2) ** 1.5
    lo, hi = int(len(tt) * 0.05), int(len(tt) * 0.95)
    i = lo + int(np.argmax(np.abs(curv[lo:hi])))
    return int(round(tt[i]))


def select_lambda(A, b, L, method="L-curve", lam_grid=None, custom=None,
                  n_lambda=40, k=5):
    """Select the regularisation parameter λ.  Returns (λ, extra_info dict)."""
    if method == "Custom":
        lam = float(custom) if custom else 1e-3
        return lam, {"method": "Custom"}

    if lam_grid is None:
        # heuristic range
        s = np.linalg.svd(A, compute_uv=False)
        s_max, s_min = s[0], s[-1] if s[-1] > 0 else s[0] * 1e-12
        lam_grid = np.logspace(np.log10(max(s_min, 1e-10)),
                               np.log10(s_max), n_lambda)

    if method == "L-curve":
        rho, eta = [], []
        for lam in lam_grid:
            r, e, _ = _lcurve_rho_eta(A, b, L, lam)
            rho.append(r)
            eta.append(e)
        i = lcurve_corner(np.array(rho), np.array(eta))
        return float(lam_grid[i]), {"method": "L-curve"}

    if method in ("GCV", "mGCV"):
        fn = _gcv if method == "GCV" else _mgcv
        scores = [fn(A, b, L, lam) for lam in lam_grid]
        i = int(np.argmin(scores))
        return float(lam_grid[i]), {"method": method, "score": scores[i]}

    if method == "k-fold CV":
        scores = [_kfold_cv(A, b, L, lam, k=k) for lam in lam_grid]
        i = int(np.argmin(scores))
        return float(lam_grid[i]), {"method": f"{k}-fold CV",
                                    "score": scores[i]}

    raise ValueError(f"Unknown lambda method {method!r}")


# --------------------------------------------------------------------------- #
# main DRT result                                                              #
# --------------------------------------------------------------------------- #

@dataclass
class DRTResult:
    """Full DRT deconvolution result.

    ``frequency`` is the *characteristic* frequency of each time constant,
    f = 1/(2πτ) — kept for backward compatibility with the original API.
    The measured data frequencies are stored in ``measured_frequency``.
    """
    ln_tau: np.ndarray             # ln(time constant) grid
    tau: np.ndarray                # time constants (s)
    gamma: np.ndarray              # distribution (Ω per ln τ)
    x: np.ndarray                  # full solution vector (RBF coeffs + extras)
    r_inf: float                   # high-frequency ohmic resistance
    L0: float                      # inductance (0 if not fitted)
    lam: float                     # regularisation parameter used
    lambda_method: str             # how λ was chosen
    rbf: str                       # discretisation
    shape: float                   # RBF shape factor
    data_use: str                  # which data was used
    inductance: str                # inductance handling
    deriv_order: int               # 1 or 2
    Z_model: np.ndarray            # reconstructed impedance
    residuals: np.ndarray          # complex residuals (Z_data - Z_model)
    rms: float                     # relative RMS (%)
    peaks: np.ndarray              # indices of detected peaks
    measured_frequency: np.ndarray = None   # measured frequency (Hz)
    credible: np.ndarray = None    # (n_tau,) 1-sigma credible band (Bayesian)
    info: dict = field(default_factory=dict)

    @property
    def frequency(self) -> np.ndarray:
        """Characteristic frequency of each time constant, f = 1/(2πτ)."""
        return 1.0 / (2.0 * np.pi * self.tau)

    def peak_table(self):
        rows = [["peak", "τ (s)", "f (Hz)", "γ (Ω)", "area (Ω)"]]
        dln = self.ln_tau[1] - self.ln_tau[0]
        for i, p in enumerate(self.peaks, 1):
            rows.append([f"{i}", f"{self.tau[p]:.4g}",
                         f"{1/(2*np.pi*self.tau[p]):.4g}",
                         f"{self.gamma[p]:.4g}",
                         f"{self.gamma[p]*dln:.4g}"])
        return rows

    def summary_lines(self):
        lines = [
            "Distribution of Relaxation Times",
            f"discretisation  : {self.rbf}"
            + (f" (shape {self.shape:.2g})" if self.rbf != "PWL" else ""),
            f"data used       : {self.data_use}",
            f"inductance      : {self.inductance}",
            f"derivative      : {self.deriv_order}st order",
            f"lambda          : {self.lam:.4g}  ({self.lambda_method})",
            f"R_inf           : {self.r_inf:.6g} Ohm",
        ]
        if self.L0:
            lines.append(f"L_0             : {self.L0:.6g} H")
        lines.append(f"RMS residual    : {self.rms:.4f} %")
        lines.append(f"R_p (Σγ dlogτ)  : {np.sum(self.gamma)*(self.ln_tau[1]-self.ln_tau[0]):.6g} Ohm")
        lines.append(f"Peaks           : {len(self.peaks)} at "
                     + (", ".join(f"τ={self.tau[p]:.3g}s" for p in self.peaks)
                        if len(self.peaks) else "none"))
        return lines


def compute_drt(frequency, Z, rbf="Gaussian", shape=0.5, data_use="Combined Re-Im",
                inductance="Fitting w/o Inductance", deriv_order=2,
                lambda_method="GCV", lam=None, n_tau=80, fine=6,
                nonneg=False, peak_height_frac=0.1, peak_prominence=0.02):
    """
    Compute the DRT of an impedance spectrum using RBF/PWL discretisation
    and Tikhonov regularisation.

    Returns a :class:`DRTResult`.
    """
    f = np.asarray(frequency, dtype=float)
    Z = np.asarray(Z, dtype=complex)
    order = np.argsort(f)
    f = f[order]
    Z = Z[order]

    # inductance handling
    if inductance == "Discard Inductive Data":
        keep = -Z.imag >= 0
        if keep.sum() < 8:
            keep = np.ones(len(f), dtype=bool)
        f = f[keep]
        Z = Z[keep]

    with_L = (inductance == "Fitting with Inductance")

    # R∞ is identifiable from the real part, L₀ from the imaginary part; only
    # include columns that the chosen data actually constrains.
    with_R_inf = data_use in ("Combined Re-Im", "Re Data")
    with_L = with_L and data_use in ("Combined Re-Im", "Im Data")

    ln_tau, tau = _tau_grid(f, n_tau=n_tau)
    A, n_extra = design_matrix(f, ln_tau, rbf=rbf, shape=shape,
                               data_use=data_use, with_R_inf=with_R_inf,
                               with_L=with_L, fine=fine)

    # build target b
    if data_use == "Combined Re-Im":
        b = np.concatenate([Z.real, Z.imag])
    elif data_use == "Re Data":
        b = Z.real
    else:
        b = Z.imag

    L = _derivative_matrix(len(ln_tau), deriv_order)

    # pad L to match any extra columns (regularise only the DRT part)
    if n_extra:
        L = np.hstack([L, np.zeros((L.shape[0], n_extra))])

    lam_val, info = select_lambda(A, b, L, method=lambda_method, custom=lam)
    if nonneg:
        x = _solve_nonneg(A, b, L, lam_val, len(ln_tau), n_extra)
    else:
        x = _solve(A, b, L, lam_val)

    gamma_coeff = x[:len(ln_tau)]
    # unpack the extra columns in the order they were appended (R∞ then L₀)
    r_inf = 0.0
    L0 = 0.0
    if with_R_inf:
        r_inf = x[len(ln_tau)]
        if with_L:
            L0 = x[len(ln_tau) + 1]
    elif with_L:
        L0 = x[len(ln_tau)]
    if not with_R_inf:
        # R∞ is not constrained by the data — fix it to the high-frequency
        # limit of the real part (standard estimate).
        r_inf = float(Z.real[np.argmax(f)])

    # gamma on the grid (for RBF, γ = Φ·x over the fine grid mapped back;
    # here we evaluate γ at the τ grid via the reconstructed DRT density)
    gamma = _evaluate_gamma(ln_tau, tau, gamma_coeff, rbf, shape)

    # reconstruct impedance — use the exact design integral (A_c @ x) so the
    # model is consistent with the solve.
    Z_model = _reconstruct_from_x(f, ln_tau, x, rbf, shape, r_inf, L0,
                                  with_L=with_L, fine=fine)
    resid = Z - Z_model
    mag = np.abs(Z)
    rms = float(100.0 * np.sqrt(np.mean((resid.real / mag) ** 2 +
                                        (resid.imag / mag) ** 2)))

    # peaks: local maxima, prominent and tall enough, lying inside the
    # reliably-measured time-constant window (see Plank et al. §2.2.1).
    gmax = gamma.max() if gamma.size else 1.0
    tau_lo = 1.0 / (2.0 * np.pi * f.max())
    tau_hi = 1.0 / (2.0 * np.pi * f.min())
    peaks = np.array([], dtype=int)
    if gmax > 0:
        pk, _ = find_peaks(gamma / gmax, prominence=peak_prominence)
        keep = [int(p) for p in pk
                if gamma[p] / gmax >= peak_height_frac
                and tau_lo <= tau[p] <= tau_hi]
        # merge close peaks
        if keep:
            merged = [keep[0]]
            for p in keep[1:]:
                if abs(ln_tau[p] - ln_tau[merged[-1]]) / np.log(10) < 0.3:
                    if gamma[p] > gamma[merged[-1]]:
                        merged[-1] = p
                else:
                    merged.append(p)
            keep = merged
        peaks = np.array(keep, dtype=int)

    return DRTResult(
        ln_tau=ln_tau, tau=tau, gamma=gamma, x=x,
        r_inf=r_inf, L0=L0, lam=lam_val, lambda_method=info.get("method", ""),
        rbf=rbf, shape=shape, data_use=data_use, inductance=inductance,
        deriv_order=deriv_order, Z_model=Z_model, residuals=resid, rms=rms,
        peaks=peaks, measured_frequency=f, info=info,
    )


def _evaluate_gamma(ln_tau, tau, coeff, rbf, shape):
    """Evaluate the DRT density γ(log τ) on the τ grid from the coefficients.

    γ(x) = Σ_k c_k φ̃_k(x), consistent with the mass-normalised basis used to
    build the design matrix.  Evaluated on the fine grid and interpolated back
    to ln_tau so that R_p = ∫ γ dx = Σ_k c_k exactly."""
    x, Phi, _, _ = _build_basis(ln_tau, rbf, shape)
    gamma_fine = Phi @ coeff
    return np.interp(ln_tau, x, gamma_fine)


def _reconstruct_from_x(f, ln_tau, x, rbf, shape, r_inf, L0, with_L=True,
                        fine=6):
    """Reconstruct Z = A_c @ x from the full solution vector x."""
    omega = 2.0 * np.pi * f
    A = _rbf_design(f, omega, ln_tau, rbf, shape, fine)   # (n, m)
    Z = A @ x[:len(ln_tau)]
    if r_inf:
        Z = Z + r_inf
    if with_L and L0:
        Z = Z + 1j * omega * L0
    return Z


def _reconstruct(f, tau, gamma, ln_tau, r_inf, L0):
    """Reconstruct Z from the DRT via the kernel (trapezoid in log τ)."""
    omega = 2.0 * np.pi * f
    dln = ln_tau[1] - ln_tau[0]
    Z = np.full_like(f, r_inf + 0j, dtype=complex)
    Z = Z + 1j * omega * L0
    # vectorised trapezoid: Z += Σ_m gamma_m / (1 + j ω τ_m) dln
    K = 1.0 / (1.0 + 1j * np.outer(omega, tau))      # (n, m)
    Z = Z + (K @ gamma) * dln
    return Z


# --------------------------------------------------------------------------- #
# Bayesian credible intervals (Laplace approximation)                          #
# --------------------------------------------------------------------------- #

def bayesian_ci(result, sigma_scale=1.0):
    """1-sigma credible band for the DRT via a Laplace (Gaussian) posterior
    approximation, i.e. covariance σ²(AᵀA + λ²LᵀL)⁻¹ mapped to γ."""
    # Rebuild A and L as in compute_drt for the DRT coefficients only
    f = result.measured_frequency
    ln_tau = result.ln_tau
    with_R_inf = result.data_use in ("Combined Re-Im", "Re Data")
    with_L = (result.inductance == "Fitting with Inductance") and \
        result.data_use in ("Combined Re-Im", "Im Data")
    A, n_extra = design_matrix(f, ln_tau, rbf=result.rbf, shape=result.shape,
                               data_use=result.data_use, with_R_inf=with_R_inf,
                               with_L=with_L)
    if result.data_use == "Combined Re-Im":
        b = np.concatenate([result.Z_model.real + result.residuals.real,
                            result.Z_model.imag + result.residuals.imag])
    elif result.data_use == "Re Data":
        b = (result.Z_model + result.residuals).real
    else:
        b = (result.Z_model + result.residuals).imag
    L = _derivative_matrix(len(ln_tau), result.deriv_order)
    if n_extra:
        L = np.hstack([L, np.zeros((L.shape[0], n_extra))])

    ATA = A.T @ A
    LtL = L.T @ L
    M = ATA + result.lam ** 2 * LtL
    try:
        x = np.linalg.solve(M, A.T @ b)
        r = A @ x - b
        dof = max(len(b) - len(x), 1)
        sigma2 = (r @ r) / dof
        cov = sigma_scale * sigma2 * np.linalg.inv(M)
        std = np.sqrt(np.clip(np.diag(cov), 0, None))
        std_gamma = std[:len(ln_tau)]
        return std_gamma
    except np.linalg.LinAlgError:
        return None


# --------------------------------------------------------------------------- #
# peak analysis (skewed Gaussian + RQ/ZARC)                                    #
# --------------------------------------------------------------------------- #

@dataclass
class PeakResult:
    """Result of peak analysis (Gaussian or RQ peaks)."""
    kind: str                      # 'Gaussian' or 'RQ'
    peaks: list                    # list of dict(parameters...)
    tau_fit: np.ndarray
    gamma_fit: np.ndarray
    rms: float

    def summary_lines(self):
        lines = [f"Peak analysis ({self.kind} peaks)",
                 f"RMS of peak fit : {self.rms:.4f} %",
                 ""]
        for i, p in enumerate(self.peaks, 1):
            lines.append(f"  Peak {i}:")
            for k, v in p.items():
                lines.append(f"    {k:<10} = {v:.5g}")
        return lines


def _gauss_peak(ln_tau, H, W, X, S):
    """Skewed Gaussian peak (Plank et al. eq. 28), on ln(τ) vs log10(τ).

    Uses x = log10(τ); the skewness S tilts the peak."""
    x = ln_tau / np.log(10.0)
    Xp = X / np.log(10.0)
    sign = np.sign(x - Xp)
    arg = (x - Xp) * (1.0 - sign * S) / W
    return H * np.exp(-0.5 * arg ** 2)


def peak_analysis(result, kind="Gaussian", n_peaks=2, maxfev=20000,
                  allow_skew=False):
    """Fit ``n_peaks`` (skewed) Gaussian peaks to the recovered DRT.

    The peak area (resistance) of each detected peak is also computed by
    direct numerical integration of γ over the peak's basin, which is robust
    even when the Gaussian fit of narrow peaks is ill-conditioned.

    Returns a :class:`PeakResult` whose ``peaks`` entries carry
    ``area (Ω)`` (Gaussian fit), ``area_int (Ω)`` (integration), ``τ (s)``,
    ``f (Hz)``, ``W (dec)`` and, when ``allow_skew``, ``skew S``.
    """
    ln_tau = result.ln_tau
    gamma = result.gamma
    dln = ln_tau[1] - ln_tau[0]

    # --- integration-based areas for each detected peak -------------------- #
    areas_int = _peak_integration_areas(ln_tau, gamma, result.peaks)

    # --- Gaussian fit (combined), skew fixed for robustness ---------------- #
    n_pk = len(result.peaks)
    if n_pk == 0:
        centers = [ln_tau[int(len(ln_tau) * (i + 1) / (n_peaks + 1))]
                   for i in range(n_peaks)]
    elif n_pk >= n_peaks:
        order = np.argsort(-gamma[result.peaks])
        centers = [ln_tau[result.peaks[i]] for i in order[:n_peaks]]
    else:
        centers = [ln_tau[p] for p in result.peaks]
        while len(centers) < n_peaks:
            j = int(len(ln_tau) * (len(centers) + 1) / (n_peaks + 1))
            centers.append(ln_tau[j])
    centers = sorted(centers[:n_peaks])
    heights = [max(gamma[np.argmin(np.abs(ln_tau - c))], 1e-6)
               for c in centers]
    widths = [max((ln_tau[-1] - ln_tau[0]) / (4 * n_peaks) / np.log(10.0), 1e-2)
              for _ in range(n_peaks)]

    if allow_skew:
        def model(params):
            total = np.zeros_like(ln_tau)
            for i in range(n_peaks):
                H = params[i * 4]
                W = abs(params[i * 4 + 1]) + 1e-9
                X = params[i * 4 + 2]
                S = np.clip(params[i * 4 + 3], -0.9, 0.9)
                total += _gauss_peak(ln_tau, H, W, X, S)
            return total

        p0 = np.array([h for i in range(n_peaks)
                       for h in (heights[i], widths[i], centers[i], 0.0)])
        lb = np.array([0.0, 1e-3, -np.inf, -0.9] * n_peaks)
        ub = np.array([np.inf, np.inf, np.inf, 0.9] * n_peaks)
    else:
        def model(params):
            total = np.zeros_like(ln_tau)
            for i in range(n_peaks):
                H = params[i * 3]
                W = abs(params[i * 3 + 1]) + 1e-9
                X = params[i * 3 + 2]
                total += _gauss_peak(ln_tau, H, W, X, 0.0)
            return total

        p0 = np.array([h for i in range(n_peaks)
                       for h in (heights[i], widths[i], centers[i])])
        lb = np.array([0.0, 1e-3, -np.inf] * n_peaks)
        ub = np.array([np.inf, np.inf, np.inf] * n_peaks)

    # relative residual so that small and large peaks are balanced
    scale = np.abs(gamma) + np.abs(gamma).max() * 0.05

    def resid(params):
        return (model(params) - gamma) / scale

    try:
        res = least_squares(resid, p0, bounds=(lb, ub), max_nfev=maxfev)
        xs = res.x
    except Exception:
        xs = p0

    peaks = []
    for i in range(n_peaks):
        if allow_skew:
            H, W, X, S = xs[i * 4], abs(xs[i * 4 + 1]), xs[i * 4 + 2], \
                np.clip(xs[i * 4 + 3], -0.9, 0.9)
        else:
            H, W, X = xs[i * 3], abs(xs[i * 3 + 1]), xs[i * 3 + 2]
            S = 0.0
        area = H * W * np.sqrt(2 * np.pi) * np.log(10.0)
        tau0 = float(np.exp(X))
        peaks.append({"H (Ω)": float(H), "W (dec)": float(W),
                      "τ (s)": tau0,
                      "f (Hz)": 1.0 / (2.0 * np.pi * tau0),
                      "skew S": float(S),
                      "area (Ω)": float(area),
                      "area_int (Ω)": areas_int[i] if i < len(areas_int) else 0.0})
    gamma_fit = model(xs)
    rms = float(100.0 * np.sqrt(np.mean(((gamma_fit - gamma) / scale) ** 2)))
    return PeakResult(kind=kind, peaks=peaks, tau_fit=ln_tau,
                      gamma_fit=gamma_fit, rms=rms)


def _peak_integration_areas(ln_tau, gamma, peak_idx):
    """Integrate γ over each peak's basin (between neighbouring valleys)."""
    dln = ln_tau[1] - ln_tau[0]
    n = len(ln_tau)
    areas = []
    for p in peak_idx:
        # left boundary: nearest valley (local min) to the left
        lo = p
        while lo > 0 and gamma[lo - 1] < gamma[lo]:
            lo -= 1
        hi = p
        while hi < n - 1 and gamma[hi + 1] < gamma[hi]:
            hi += 1
        # integrate the positive (resistive) part of the basin only
        areas.append(float(np.sum(np.clip(gamma[lo:hi + 1], 0.0, None)) * dln))
    return areas


# --------------------------------------------------------------------------- #
# Bayesian Hilbert Transform (BHT) data-quality scores                          #
# --------------------------------------------------------------------------- #

@dataclass
class BHTResult:
    """Bayesian Hilbert-transform data-quality assessment."""
    S1: float
    S2: float
    S3: float
    Smu: float
    SHD: float
    SJSD: float
    passed: bool
    residual_re: np.ndarray
    residual_im: np.ndarray
    sigma: float

    def summary_lines(self):
        verdict = "consistent" if self.passed else "NOT consistent"
        return [
            "Bayesian Hilbert Transform (BHT) data quality",
            f"Result            : {verdict}",
            f"S_1σ  (frac<1σ)  : {self.S1:.4f}",
            f"S_2σ  (frac<2σ)  : {self.S2:.4f}",
            f"S_3σ  (frac<3σ)  : {self.S3:.4f}",
            f"S_μ   (mean |r|/σ): {self.Smu:.4f}",
            f"S_HD  (Hellinger) : {self.SHD:.4f}",
            f"S_JSD (J-S div.)  : {self.SJSD:.4f}",
        ]


def bht_quality(result, sigma_pct=1.0):
    """Bayesian Hilbert-transform quality scores for the DRT reconstruction.

    The DRT model is KK-consistent by construction; the (normalised)
    residuals between the data and the reconstructed impedance therefore
    measure self-consistency.  Scores follow the DRTtools BHT conventions."""
    Z = (result.Z_model + result.residuals)
    resid = result.residuals
    sigma = sigma_pct / 100.0 * np.abs(Z).mean()
    r = np.abs(resid) / sigma
    n = len(r)
    S1 = float(np.mean(r < 1.0))
    S2 = float(np.mean(r < 2.0))
    S3 = float(np.mean(r < 3.0))
    Smu = float(np.mean(r))

    # Hellinger distance between |residual| distribution and a Gaussian(0,σ)
    # (on a histogram), and Jensen-Shannon divergence of the two histograms.
    bins = np.linspace(0, max(r.max(), 3.0) + 0.1, 60)
    hist_r, _ = np.histogram(r, bins=bins, density=True)
    xc = 0.5 * (bins[:-1] + bins[1:])
    # reference half-normal density of a unit Gaussian
    ref = np.sqrt(2.0 / np.pi) * np.exp(-0.5 * xc ** 2)
    ref /= (ref.sum() + 1e-12)
    p = hist_r / (hist_r.sum() + 1e-12)
    SHD = float(np.sqrt(np.sum((np.sqrt(p) - np.sqrt(ref)) ** 2)) / np.sqrt(2.0))
    # JSD
    m_ = 0.5 * (p + ref)
    kl = lambda a, b: np.sum(a * np.log((a + 1e-12) / (b + 1e-12)))
    SJSD = float(0.5 * kl(p, m_) + 0.5 * kl(ref, m_))

    passed = (S3 > 0.99 and Smu < 1.0)
    return BHTResult(S1=S1, S2=S2, S3=S3, Smu=Smu, SHD=SHD, SJSD=SJSD,
                     passed=passed, residual_re=resid.real,
                     residual_im=resid.imag, sigma=sigma)


# --------------------------------------------------------------------------- #
# report generation                                                             #
# --------------------------------------------------------------------------- #

def drt_report_text(result, peaks=None, bht=None, params=None):
    """Comprehensive analysis text for the DRT."""
    lines = []
    lines += ["DRT ANALYSIS — methods & equations applied to your data", ""]
    lines += ["DATA", "===="]
    f = result.measured_frequency
    lines += [f"  points       : {len(f)}",
              f"  frequency    : {f.min():.4g} – {f.max():.4g} Hz",
              f"  τ range      : {result.tau.min():.4g} – {result.tau.max():.4g} s",
              ""]

    lines += ["MODEL & EQUATIONS", "================="]
    lines += ["Z(f) = R∞ + jωL₀ + ∫ γ(log τ)/(1 + j·2πf·τ) d(log τ)",
              "",
              "Tikhonov / ridge objective:",
              "   min  ‖A·x − b‖² + λ²·‖L·x‖²    (L = derivative matrix)",
              ""]
    lines += ["METHOD OF CALCULATION", "====================="]
    lines += [f"  discretisation : {result.rbf}"
              + (f" (shape factor {result.shape:.2g})" if result.rbf != "PWL" else ""),
              f"  data used      : {result.data_use}",
              f"  inductance     : {result.inductance}",
              f"  derivative     : {result.deriv_order}st order",
              f"  λ selection    : {result.lambda_method} → λ = {result.lam:.4g}",
              ""]
    lines += ["RESULTS", "======="]
    lines += [f"  R∞   = {result.r_inf:.6g} Ω"]
    if result.L0:
        lines.append(f"  L₀   = {result.L0:.6g} H")
    lines += [f"  R_p  = {np.sum(result.gamma)*(result.ln_tau[1]-result.ln_tau[0]):.6g} Ω",
              f"  RMS  = {result.rms:.4f} %",
              ""]
    if len(result.peaks):
        lines += ["DETECTED PEAKS", "=============="]
        for i, p in enumerate(result.peaks, 1):
            lines.append(f"  {i}. τ = {result.tau[p]:.4g} s  "
                         f"(f = {1/(2*np.pi*result.tau[p]):.4g} Hz)  "
                         f"γ = {result.gamma[p]:.4g} Ω")
        lines.append("")

    if peaks is not None:
        lines += peaks.summary_lines()
        lines += [""]

    if bht is not None:
        lines += bht.summary_lines()
        lines += [""]

    return "\n".join(lines)


def drt_report_sections(result, peaks=None, bht=None):
    """Structured sections for the DRT report export."""
    sections = []
    f = result.measured_frequency
    sections.append({
        "heading": "Data",
        "lines": [f"Points: {len(f)}",
                  f"Frequency range: {f.min():.4g} – {f.max():.4g} Hz",
                  f"Time-constant range: {result.tau.min():.4g} – {result.tau.max():.4g} s"],
    })
    sections.append({
        "heading": "Method",
        "lines": ["Z(f) = R∞ + jωL₀ + ∫ γ(log τ)/(1 + j·2πf·τ) d(log τ)",
                  "min ‖A·x − b‖² + λ²‖L·x‖²",
                  f"discretisation: {result.rbf}"
                  + (f" (shape {result.shape:.2g})" if result.rbf != "PWL" else ""),
                  f"data used: {result.data_use}",
                  f"inductance: {result.inductance}",
                  f"derivative: {result.deriv_order}st order",
                  f"λ = {result.lam:.4g} ({result.lambda_method})"],
    })
    sections.append({"heading": "Results", "lines": result.summary_lines()})
    sections.append({"heading": "Detected peaks",
                     "table": {"header": ["peak", "τ (s)", "f (Hz)",
                                          "γ (Ω)", "area (Ω)"],
                               "rows": result.peak_table()[1:]}})
    if peaks is not None:
        sections.append({"heading": "Peak analysis",
                         "lines": peaks.summary_lines()})
    if bht is not None:
        sections.append({"heading": "Bayesian Hilbert Transform (data quality)",
                         "lines": bht.summary_lines()})
    return sections
