"""
Nonlinear least-squares fitting of equivalent circuits to impedance data.

The engine fits the complex impedance using :class:`scipy.optimize.least_squares`
on a real residual vector built from the real and imaginary parts.  Several
residual weightings are supported:

``unit``          w = 1
``modulus``       w = 1/|Z|        (default — standard for EIS)
``proportional``  w = 1/|Z|²

Parameter uncertainties are estimated from the Jacobian at the solution and the
residual variance; correlation and AIC/BIC statistics are also reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from .circuit import Circuit

__all__ = ["fit_circuit", "FitResult", "WEIGHT_MODES"]

WEIGHT_MODES = ("unit", "modulus", "proportional")


@dataclass
class FitResult:
    """Full results of a fit."""
    circuit_text: str
    parameter_names: list
    values: np.ndarray            # optimised values (all parameters, in order)
    std_errors: np.ndarray        # 1-sigma uncertainties (fixed params -> 0)
    relative_errors: np.ndarray   # |std/value| * 100
    fixed: np.ndarray             # boolean mask of fixed parameters
    covariance: np.ndarray        # full covariance matrix (fixed -> 0)
    correlation: np.ndarray       # correlation matrix
    chi2: float                   # weighted sum of squared residuals
    red_chi2: float               # chi2 / dof
    rms: float                    # sqrt(chi2 / n_residuals)
    aic: float
    bic: float
    weights_mode: str
    success: bool
    message: str
    nfev: int
    n_free: int
    n_points: int
    Z_model: np.ndarray           # modelled impedance at the data frequencies
    residuals: np.ndarray         # complex residuals (Z_data - Z_model)
    # keep raw data for reporting
    frequency: np.ndarray = field(default=None, repr=False)
    Z_data: np.ndarray = field(default=None, repr=False)

    def value(self, name: str) -> float:
        i = self.parameter_names.index(name)
        return float(self.values[i])

    def std(self, name: str) -> float:
        i = self.parameter_names.index(name)
        return float(self.std_errors[i])

    def summary_lines(self) -> list:
        """Human-readable summary text."""
        n = len(self.parameter_names)
        lines = [
            f"Circuit        : {self.circuit_text}",
            f"Weighting      : {self.weights_mode}",
            f"Points         : {self.n_points}   free params: {self.n_free}",
            f"Converged      : {self.success}   ({self.message})",
            f"SSE (weighted) : {self.chi2:.6g}",
            f"Reduced chi^2  : {self.red_chi2:.6g}",
            f"RMS residual   : {self.rms:.6g}",
            f"AIC            : {self.aic:.6g}",
            f"BIC            : {self.bic:.6g}",
            "",
            "Parameters:",
        ]
        for i in range(n):
            nm = self.parameter_names[i]
            v = self.values[i]
            s = self.std_errors[i]
            rel = self.relative_errors[i]
            flag = " (fixed)" if self.fixed[i] else ""
            if s > 0 and np.isfinite(s):
                lines.append(f"  {nm:<6} = {v: .6e}  ± {s:.3e}  ({rel:.2f}%){flag}")
            else:
                lines.append(f"  {nm:<6} = {v: .6e}{flag}")
        return lines


def _weight_vector(Z: np.ndarray, mode: str) -> np.ndarray:
    if mode == "unit":
        return np.ones_like(Z, dtype=float)
    if mode == "modulus":
        return 1.0 / np.abs(Z)
    if mode == "proportional":
        return 1.0 / np.abs(Z) ** 2
    raise ValueError(f"Unknown weight mode {mode!r}. "
                     f"Choose from {WEIGHT_MODES}.")


def fit_circuit(circuit_text, frequency, Z, initial=None, bounds=None,
                fixed=None, weights="modulus", method="trf",
                xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=100000):
    """
    Fit an equivalent circuit to impedance data.

    Parameters
    ----------
    circuit_text : str
        Circuit string (see :mod:`eis.circuit`).
    frequency : array_like
        Frequency in Hz.
    Z : array_like
        Complex impedance.
    initial : dict, optional
        Starting values ``{param_name: value}``. Missing values use defaults.
    bounds : dict, optional
        ``{param_name: (low, high)}``; missing values use element defaults.
    fixed : iterable of str, optional
        Parameter names held constant at their initial values.
    weights : {'unit', 'modulus', 'proportional'}
        Residual weighting.
    method, xtol, ftol, gtol, max_nfev
        Passed to :func:`scipy.optimize.least_squares`.

    Returns
    -------
    FitResult
    """
    circuit = Circuit(circuit_text)
    names = circuit.parameter_names
    meta = {m["name"]: m for m in circuit.metadata()}

    frequency = np.asarray(frequency, dtype=float)
    Z = np.asarray(Z, dtype=complex)
    omega = 2.0 * np.pi * frequency

    fixed = set(fixed or ())

    # --- build initial vector and bounds ----------------------------------- #
    x0 = np.empty(len(names))
    lb = np.empty(len(names))
    ub = np.empty(len(names))
    is_fixed = np.zeros(len(names), dtype=bool)

    for i, nm in enumerate(names):
        m = meta[nm]
        x0[i] = initial[nm] if (initial and nm in initial) else m["default"]
        lo, hi = m["bounds"]
        if bounds and nm in bounds:
            lo, hi = bounds[nm]
        if nm in fixed:
            lb[i] = ub[i] = x0[i]
            is_fixed[i] = True
        else:
            lb[i] = -np.inf if lo is None else lo
            ub[i] = np.inf if hi is None else hi

    free = ~is_fixed
    free_idx = np.where(free)[0]

    # --- residual function -------------------------------------------------- #
    w = _weight_vector(Z, weights)

    def params_from_x(xfree):
        p = dict(zip(names, x0))          # start from full initial (fixed kept)
        for j, idx in enumerate(free_idx):
            p[names[idx]] = xfree[j]
        return p

    def residual(xfree):
        p = params_from_x(xfree)
        Zm = circuit.evaluate(p, omega)
        d = Zm - Z
        return np.concatenate([w * d.real, w * d.imag])

    # --- solve -------------------------------------------------------------- #
    xfree0 = x0[free_idx]
    lb_f = lb[free_idx]
    ub_f = ub[free_idx]

    result = least_squares(residual, xfree0, bounds=(lb_f, ub_f),
                           method=method, xtol=xtol, ftol=ftol,
                           gtol=gtol, max_nfev=max_nfev)

    p_opt = params_from_x(result.x)
    x_opt = np.array([p_opt[nm] for nm in names])

    Z_model = circuit.evaluate(p_opt, omega)
    resid_cplx = Z - Z_model

    n_resid = 2 * len(Z)
    n_free = int(free.sum())
    dof = max(n_resid - n_free, 1)

    chi2 = float(2.0 * result.cost)          # sum of squared weighted residuals
    red_chi2 = chi2 / dof
    rms = np.sqrt(chi2 / n_resid)

    # --- covariance / errors ------------------------------------------------ #
    J = result.jac                       # (n_resid, n_free)
    cov_full = np.zeros((len(names), len(names)))
    std_err = np.zeros(len(names))
    if J is not None and n_free > 0 and J.shape[0] > n_free:
        try:
            s2 = chi2 / dof
            cov_free = s2 * np.linalg.pinv(J.T @ J)
            for a, ia in enumerate(free_idx):
                for b, ib in enumerate(free_idx):
                    cov_full[ia, ib] = cov_free[a, b]
            var = np.diag(cov_full)
            std_err = np.sqrt(np.clip(var, 0, None))
        except np.linalg.LinAlgError:
            std_err = np.zeros(len(names))

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        rel_err = np.where(np.abs(x_opt) > 0,
                           100.0 * std_err / np.abs(x_opt), np.inf)
        rel_err = np.where(np.isfinite(rel_err), rel_err, np.inf)

    # correlation matrix
    corr = np.zeros_like(cov_full)
    d = np.sqrt(np.clip(np.diag(cov_full), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = np.outer(d, d)
        corr = np.where(denom > 0, cov_full / denom, 0.0)

    # information criteria (based on chi2 = weighted SSE)
    n = n_resid
    p = n_free
    if chi2 > 0 and n > 0:
        aic = n * np.log(chi2 / n) + 2 * p
        bic = n * np.log(chi2 / n) + p * np.log(n)
    else:
        aic = bic = np.nan

    return FitResult(
        circuit_text=circuit_text,
        parameter_names=names,
        values=x_opt,
        std_errors=std_err,
        relative_errors=rel_err,
        fixed=is_fixed,
        covariance=cov_full,
        correlation=corr,
        chi2=chi2,
        red_chi2=red_chi2,
        rms=rms,
        aic=aic,
        bic=bic,
        weights_mode=weights,
        success=bool(result.success),
        message=str(result.message),
        nfev=int(result.nfev),
        n_free=n_free,
        n_points=len(Z),
        Z_model=Z_model,
        residuals=resid_cplx,
        frequency=frequency,
        Z_data=Z,
    )
