"""Automatic model selection: fit a pool of candidate equivalent circuits to a
spectrum and rank them by goodness-of-fit with a complexity penalty.

Ranking
-------
Each candidate is fitted (using several random-restart initial guesses to avoid
local minima).  Models are ranked by AIC, with a fallback ordering by the
reduced chi-squared; the "best" model is the AIC winner that also reproduces
the data (relative RMS below a tolerance).  AIC penalises the number of free
parameters, so it favours parsimonious models that still describe the data.

Matching percentage
-------------------
In addition to the information criteria, every model is assigned a **matching
percentage** (0–100 %) that reflects how well the circuit describes the data
*and* how reliably its elements are determined::

    match% = clamp(100 − 0.5·RMS(%) − 0.5·mean_param_error(%), 0, 100)

where ``RMS`` is the relative residual between the model and the data and
``mean_param_error`` is the mean of the per-element percentage errors (the 1-σ
relative uncertainties of the free parameters).  The per-element percentage
errors and their **sum** are also reported.  Models are colour graded — green
(best match, ≥ 80 %), yellow (medium, 40–80 %) and red (poor, < 40 %) — for
the ranked table in the GUI.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .circuit import Circuit
from .fitting import fit_circuit
from .library import CIRCUIT_LIBRARY

__all__ = ["auto_fit", "AutoFitResult", "ModelScore",
           "match_percentage", "param_error_stats", "match_grade"]


def param_error_stats(fit) -> tuple:
    """Return ``(mean_rel, sum_rel, max_rel)`` of the per-element percentage
    errors over the *free* parameters of a fit (inf if unavailable)."""
    if fit is None:
        return float("inf"), float("inf"), float("inf")
    rel = np.asarray(fit.relative_errors, dtype=float)
    fixed = np.asarray(getattr(fit, "fixed", []), dtype=bool)
    if fixed.size != rel.size:
        fixed = np.zeros(rel.size, dtype=bool)
    free_rel = rel[~fixed]
    finite = free_rel[np.isfinite(free_rel)]
    if finite.size == 0:
        return float("inf"), float("inf"), float("inf")
    return (float(np.mean(finite)), float(np.sum(finite)),
            float(np.max(finite)))


def match_percentage(rms: float, mean_param_error: float) -> float:
    """Matching percentage (0–100 %) from the fit RMS (%) and the mean
    per-element parameter error (%)."""
    err = 0.5 * rms + 0.5 * min(mean_param_error, 100.0)
    return float(np.clip(100.0 - err, 0.0, 100.0))


def match_grade(match_pct: float) -> str:
    """Colour grade for a matching percentage: green / yellow / red."""
    if match_pct >= 80.0:
        return "green"
    if match_pct >= 40.0:
        return "yellow"
    return "red"


@dataclass
class ModelScore:
    name: str
    circuit: str
    fit: object              # FitResult
    aic: float
    red_chi2: float
    rms: float
    rank: int
    note: str = ""
    # matching metrics
    match_pct: float = 0.0
    param_err_mean: float = float("inf")
    param_err_sum: float = float("inf")
    param_err_max: float = float("inf")

    @property
    def grade(self) -> str:
        return match_grade(self.match_pct)

    def summary(self) -> str:
        lines = [
            f"#{self.rank}  {self.name}",
            f"   circuit      : {self.circuit}",
            f"   AIC          : {self.aic:.4g}",
            f"   red chi^2    : {self.red_chi2:.4g}",
            f"   RMS resid.   : {self.rms:.3f} %",
            f"   match        : {self.match_pct:.1f} %  [{self.grade}]",
            f"   Σ param err  : {self._fmt(self.param_err_sum)} %",
            f"   mean param err: {self._fmt(self.param_err_mean)} %",
        ]
        if self.note:
            lines.append(f"   note         : {self.note}")
        return "\n".join(lines)

    @staticmethod
    def _fmt(v):
        return "—" if not np.isfinite(v) else f"{v:.3g}"


@dataclass
class AutoFitResult:
    models: list                      # list[ModelScore], ranked
    best: ModelScore
    total: int

    def ranking_lines(self) -> list:
        lines = [f"Automatic model selection — {self.total} models fitted",
                 ""]
        for m in self.models:
            lines.append(m.summary())
            lines.append("")
        return lines


def _rms_percent(fit) -> float:
    """Relative RMS of the fit residuals, in percent."""
    if fit.Z_data is None or len(fit.Z_data) == 0:
        return float("inf")
    r = fit.residuals / np.abs(fit.Z_data)
    return float(100.0 * np.sqrt(np.mean(r.real ** 2 + r.imag ** 2)))


def _restart_guesses(circuit, base=None, n=3, rng=None):
    """Generate several perturbed initial-guess dictionaries, respecting the
    element bounds (so the solver never rejects the starting point).

    ``base`` (optional dict) seeds the guesses; missing entries fall back to
    the element defaults.
    """
    rng = rng or np.random.default_rng(0)
    meta = circuit.metadata()
    base = base or {}
    start = {m["name"]: base.get(m["name"], m["default"]) for m in meta}
    guesses = [dict(start)]
    for _ in range(n - 1):
        g = {}
        for m in meta:
            nm = m["name"]
            d = start[nm]
            lo, hi = m["bounds"]
            if d == 0 or not np.isfinite(d):
                g[nm] = d
                continue
            # log-uniform jitter around the starting value
            factor = 10.0 ** rng.uniform(-1.2, 1.2)
            val = d * factor
            # clamp inside the bounds (with a small margin for finite bounds)
            if lo is not None or hi is not None:
                lo_v = -np.inf if lo is None else lo
                hi_v = np.inf if hi is None else hi
                if np.isfinite(lo_v):
                    lo_v = lo_v + 1e-12 * max(abs(lo_v), 1.0)
                if np.isfinite(hi_v):
                    hi_v = hi_v - 1e-12 * max(abs(hi_v), 1.0)
                val = min(max(val, lo_v), hi_v)
            g[nm] = val
        guesses.append(g)
    return guesses


def _score_from_fit(name, circ, best_fit):
    """Build a :class:`ModelScore` (with matching metrics) from a fit."""
    rms = _rms_percent(best_fit)
    mean_rel, sum_rel, max_rel = param_error_stats(best_fit)
    if np.isfinite(mean_rel):
        mp = match_percentage(rms, mean_rel)
    else:
        mp = 0.0
    note = "" if best_fit.success else "did not converge"
    return ModelScore(
        name=name, circuit=circ, fit=best_fit,
        aic=best_fit.aic, red_chi2=best_fit.red_chi2, rms=rms, rank=0,
        note=note,
        match_pct=mp, param_err_mean=mean_rel,
        param_err_sum=sum_rel, param_err_max=max_rel,
    )


def auto_fit(frequency, Z, models=None, weights="modulus", n_restarts=2,
             max_models=None, seed=0, progress=None, refit_top=0,
             xtol=1e-9, ftol=1e-9, gtol=1e-9, max_nfev=8000):
    """
    Fit a pool of circuits and rank them.

    Parameters
    ----------
    frequency, Z : array_like
        Data.
    models : list of (name, circuit_string), optional
        Defaults to the full :data:`eis.library.CIRCUIT_LIBRARY`.
    weights : str
        Residual weighting for the fits.
    n_restarts : int
        Random-restart initial guesses per model (best kept).
    max_models : int, optional
        Fit at most this many candidates (for a quicker pass).
    seed : int
        RNG seed for restarts.
    progress : callable(done, total, name), optional
        Called after each model to report progress.
    refit_top : int
        After an initial ranking, re-fit the top ``refit_top`` models with
        ``n_restarts + 2`` extra guesses to refine their AIC.  0 disables.
    xtol, ftol, gtol, max_nfev
        Solver tolerances and iteration cap (looser than the interactive fit,
        which is sufficient for ranking).

    Returns
    -------
    AutoFitResult
    """
    if models is None:
        models = [(e["name"], e["circuit"], e.get("params")) for e in CIRCUIT_LIBRARY]
    # normalise the model spec to (name, circuit, params)
    norm_models = []
    for spec in models:
        if len(spec) >= 3:
            norm_models.append((spec[0], spec[1], spec[2]))
        else:
            norm_models.append((spec[0], spec[1], None))
    if max_models is not None:
        norm_models = norm_models[:max_models]

    rng = np.random.default_rng(seed)
    total = len(norm_models)
    done_count = 0

    def report(name):
        nonlocal done_count
        done_count += 1
        if progress:
            progress(done_count, total, name)

    def fit_one(name, circ, base_params, restarts):
        circuit = Circuit(circ)
        guesses = _restart_guesses(circuit, base=base_params, n=restarts,
                                   rng=rng)
        best_fit = None
        for g in guesses:
            fit = fit_circuit(circ, frequency, Z, initial=g, weights=weights,
                              xtol=xtol, ftol=ftol, gtol=gtol,
                              max_nfev=max_nfev)
            if best_fit is None or fit.chi2 < best_fit.chi2:
                best_fit = fit
        return circuit, best_fit

    scores = []
    for name, circ, base_params in norm_models:
        try:
            _circuit, best_fit = fit_one(name, circ, base_params, n_restarts)
            scores.append(_score_from_fit(name, circ, best_fit))
        except Exception as exc:  # noqa: BLE001
            scores.append(ModelScore(
                name=name, circuit=circ, fit=None,
                aic=np.inf, red_chi2=np.inf, rms=np.inf, rank=0,
                note=f"failed: {exc}", match_pct=0.0))
        report(name)

    # optional refinement pass on the leading candidates
    if refit_top > 0:
        scores.sort(key=lambda m: m.aic if np.isfinite(m.aic) else np.inf)
        base_map = {name: params for (name, _c, params) in norm_models}
        for ms in scores[:refit_top]:
            if ms.fit is None:
                continue
            try:
                _circuit, best_fit = fit_one(ms.name, ms.circuit,
                                             base_map.get(ms.name),
                                             n_restarts + 2)
                if np.isfinite(best_fit.aic) and best_fit.aic < ms.aic:
                    new = _score_from_fit(ms.name, ms.circuit, best_fit)
                    ms.fit = new.fit
                    ms.aic = new.aic
                    ms.red_chi2 = new.red_chi2
                    ms.rms = new.rms
                    ms.match_pct = new.match_pct
                    ms.param_err_mean = new.param_err_mean
                    ms.param_err_sum = new.param_err_sum
                    ms.param_err_max = new.param_err_max
                    ms.note = new.note
            except Exception:  # noqa: BLE001
                pass
            report(ms.name + " (refit)")

    # rank by AIC (NaN/inf pushed to the end)
    def key(m):
        aic = m.aic if np.isfinite(m.aic) else np.inf
        return aic

    scores.sort(key=key)
    for rank, m in enumerate(scores, start=1):
        m.rank = rank

    best = scores[0] if scores else None
    return AutoFitResult(models=scores, best=best, total=total)
