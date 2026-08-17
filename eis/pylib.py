"""
PyLib — algorithms and methods implemented following the ``impedance.py``
documentation (Murbach et al., Journal of Open Source Software 5 (2020) 2349,
doi:10.21105/joss.02349).

This module reproduces the validation, preprocessing and utility routines
described in that documentation, including:

* the **Lin-KK** validation method of Schönleber et al.
  (Electrochim. Acta 131, 20–27 (2014)), with the μ over/under-fitting metric
  and automatic selection of the number of RC elements;
* the Voigt **measurement model** Kramers–Kronig test;
* the direct **Kramers–Kronig integral relations**;
* preprocessing utilities (``cropFrequencies``, ``ignoreBelowX``) and
  instrument file readers (ZPlot, Gamry, Parstat, BioLogic, Autolab,
  CH Instruments, VersaStudio, PowerSuite);
* the ``rmse`` metric and the uniform-weighting χ² objective used for fitting.

Conventions follow the PDF:

    Z(ω) = R_ohm + Σ_k R_k / (1 + j·ω·τ_k)

with logarithmically spaced time constants

    τ₁ = 1/ω_max ,  τ_M = 1/ω_min ,
    τ_k = 10^( log(τ_min) + (k−1)/(M−1) · log(τ_max/τ_min) )

and the over/under-fitting measure

    μ = 1 − Σ_{R_k<0} |R_k| / Σ_{R_k≥0} |R_k| .
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

__all__ = [
    "rmse", "crop_frequencies", "ignore_below_x",
    "calc_mu", "get_tc_distribution", "fit_lin_kk", "eval_lin_kk",
    "residuals_lin_kk", "lin_kk", "LinKKResult",
    "kk_integral_relations", "measurement_model", "MeasurementModelResult",
    "read_file", "read_zplot", "read_gamry", "read_parstat",
    "read_biologic", "read_ch_instruments", "read_autolab",
    "read_versastudio", "read_powersuite",
    "INSTRUMENTS",
]


# --------------------------------------------------------------------------- #
# utilities (from the PDF's "Fitting" / "Preprocessing" sections)             #
# --------------------------------------------------------------------------- #

def rmse(a, b):
    """Root mean squared error between two vectors:
    RMSE = sqrt( (1/n) Σ (a−b)² )."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def crop_frequencies(frequencies, Z, freqmin=0.0, freqmax=None):
    """Trim data points outside [freqmin, freqmax]."""
    f = np.asarray(frequencies, dtype=float)
    z = np.asarray(Z, dtype=complex)
    mask = f >= freqmin
    if freqmax is not None:
        mask &= f <= freqmax
    return f[mask], z[mask]


def ignore_below_x(frequencies, Z):
    """Trim data points below the x-axis (keep Z'' < 0, i.e. the first
    quadrant of the Nyquist plot)."""
    f = np.asarray(frequencies, dtype=float)
    z = np.asarray(Z, dtype=complex)
    mask = z.imag < 0
    return f[mask], z[mask]


# --------------------------------------------------------------------------- #
# Lin-KK (Schönleber et al. 2014)                                             #
# --------------------------------------------------------------------------- #

def calc_mu(Rs):
    """Under- or over-fitting measure:
    μ = 1 − Σ_{R_k<0} |R_k| / Σ_{R_k≥0} |R_k|."""
    Rs = np.asarray(Rs, dtype=float)
    neg = float(np.sum(np.abs(Rs[Rs < 0])))
    pos = float(np.sum(np.abs(Rs[Rs >= 0])))
    if pos <= 0:
        return 1.0 if neg == 0 else 0.0
    return 1.0 - neg / pos


def get_tc_distribution(f, M):
    """Logarithmically spaced time constants for the lin-KK model."""
    f = np.asarray(f, dtype=float)
    t_min = 1.0 / f.max()       # τ₁ = 1/ω_max
    t_max = 1.0 / f.min()       # τ_M = 1/ω_min
    if M == 1:
        return np.array([t_min])
    return np.logspace(np.log10(t_min), np.log10(t_max), M)


def fit_lin_kk(f, ts, M, Z, fit_type="real", add_cap=False):
    """
    Fit the lin-KK model by linear least squares.

    Parameters
    ----------
    f, ts, M, Z : frequencies, time constants, number of RC elements, impedance
    fit_type : {'real', 'imag', 'complex'}
    add_cap : bool — add a series capacitance (validates data with no
        low-frequency intercept).

    Returns
    -------
    (elements, mu) where ``elements = [R_0, R_1..R_M, C]`` (C only if add_cap)
    and ``mu`` is the over/under-fitting measure.
    """
    f = np.asarray(f, dtype=float)
    Z = np.asarray(Z, dtype=complex)
    ts = np.asarray(ts, dtype=float)
    n = len(f)
    m = len(ts)

    mag = np.abs(Z)
    A_re = np.zeros((n, m + 1))
    A_im = np.zeros((n, m + 1))
    A_re[:, 0] = 1.0 / mag
    A_im[:, 0] = 0.0
    for k, tau in enumerate(ts):
        base = 1.0 / mag / (1.0 + 1j * 2.0 * np.pi * f * tau)
        A_re[:, k + 1] = base.real
        A_im[:, k + 1] = base.imag

    b_re = Z.real / mag
    b_im = Z.imag / mag

    if add_cap:
        # series capacitance: Z_C/|Z| = -j/(ωC|Z|), linear in 1/C
        cap_re = np.zeros(n)
        cap_im = -1.0 / (2.0 * np.pi * f * mag)
        A_re = np.column_stack([A_re, cap_re])
        A_im = np.column_stack([A_im, cap_im])

    if fit_type == "real":
        x = np.linalg.lstsq(A_re, b_re, rcond=None)[0]
        R0, Rk = x[0], x[1:m + 1]
        C = 1.0 / x[-1] if add_cap else None
    elif fit_type == "imag":
        x = np.linalg.lstsq(A_im, b_im, rcond=None)[0]
        R0, Rk = 0.0, x[1:m + 1]
        C = 1.0 / x[-1] if add_cap else None
    elif fit_type == "complex":
        A = np.vstack([A_re, A_im])
        b = np.concatenate([b_re, b_im])
        x = np.linalg.lstsq(A, b, rcond=None)[0]
        R0, Rk = x[0], x[1:m + 1]
        C = 1.0 / x[-1] if add_cap else None
    else:
        raise ValueError(f"fit_type must be 'real', 'imag' or 'complex', "
                         f"got {fit_type!r}")

    elements = [R0] + list(Rk) + ([C] if add_cap else [])
    mu = calc_mu(Rk)
    return np.asarray(elements), mu


def eval_lin_kk(elements, ts, f, add_cap=False):
    """Build the lin-KK model impedance Z = R_0 + Σ R_k/(1+jωτ_k)
    (+ 1/(jωC) if add_cap) from the fitted elements."""
    f = np.asarray(f, dtype=float)
    ts = np.asarray(ts, dtype=float)
    omega = 2.0 * np.pi * f
    R0 = elements[0]
    Rk = elements[1:len(ts) + 1]
    Z = np.full_like(f, R0 + 0j, dtype=complex)
    for R, tau in zip(Rk, ts):
        Z = Z + R / (1.0 + 1j * omega * tau)
    if add_cap:
        C = elements[-1]
        Z = Z + 1.0 / (1j * omega * C)
    return Z


def residuals_lin_kk(Z, Z_fit):
    """Relative residuals, normalised by |Z|:
    (Re(Z)−Re(Z_fit))/|Z| and (Im(Z)−Im(Z_fit))/|Z|."""
    Z = np.asarray(Z, dtype=complex)
    Z_fit = np.asarray(Z_fit, dtype=complex)
    mag = np.abs(Z)
    return (Z.real - Z_fit.real) / mag, (Z.imag - Z_fit.imag) / mag


@dataclass
class LinKKResult:
    """Results of the lin-KK validity test."""
    M: int
    mu: float
    Z_fit: np.ndarray
    res_real: np.ndarray
    res_imag: np.ndarray
    elements: np.ndarray
    ts: np.ndarray
    fit_type: str
    add_cap: bool
    residual_rms: float           # mean |residual| (in %)

    @property
    def passed(self):
        return self.residual_rms < 1.0

    def summary_lines(self) -> list:
        verdict = "VALID" if self.passed else "INVALID"
        lines = [
            "Lin-KK validation (Schönleber et al. 2014)",
            f"Result          : {verdict}",
            f"RC elements (M) : {self.M}",
            f"mu              : {self.mu:.4f}",
            f"fit type        : {self.fit_type}"
            + ("  + series C" if self.add_cap else ""),
            f"residual RMS    : {self.residual_rms:.4f} %",
        ]
        return lines


def lin_kk(f, Z, c=0.85, max_M=50, fit_type="real", add_cap=False,
           residual_threshold_pct=1.0):
    """
    The lin-KK method for validating linearity of an impedance spectrum
    (Schönleber et al., Electrochim. Acta 131, 20-27 (2014)).

    Parameters
    ----------
    f, Z : frequencies (Hz) and complex impedance.
    c : float or None — cutoff for μ.  The number of RC elements is increased
        (from M=3 up to max_M) until μ < c.  If None, the manual mode is used
        and exactly max_M RC elements are fitted.
    max_M : int — maximum number of RC elements.
    fit_type : {'real', 'imag', 'complex'} — which data component is fitted.
    add_cap : bool — add a series capacitance for data with no low-frequency
        intercept.
    residual_threshold_pct : float — residual RMS (%) above which the data is
        flagged non-valid.

    Returns
    -------
    LinKKResult
    """
    f = np.asarray(f, dtype=float)
    Z = np.asarray(Z, dtype=complex)
    order = np.argsort(f)
    f = f[order]
    Z = Z[order]

    if c is None:
        M = int(max_M)
        ts = get_tc_distribution(f, M)
        elements, mu = fit_lin_kk(f, ts, M, Z, fit_type, add_cap)
    else:
        M = 0
        mu = 1.0
        elements = None
        ts = None
        while mu > c and M < max_M:
            M = max(M + 1, 3)
            ts = get_tc_distribution(f, M)
            elements, mu = fit_lin_kk(f, ts, M, Z, fit_type, add_cap)

    Z_fit = eval_lin_kk(elements, ts, f, add_cap)
    res_real, res_imag = residuals_lin_kk(Z, Z_fit)
    rms_pct = 100.0 * float(np.sqrt(np.mean(res_real ** 2 + res_imag ** 2)))

    return LinKKResult(
        M=M, mu=mu, Z_fit=Z_fit, res_real=res_real, res_imag=res_imag,
        elements=elements, ts=ts, fit_type=fit_type, add_cap=add_cap,
        residual_rms=rms_pct,
    )


# --------------------------------------------------------------------------- #
# measurement model (Voigt) — the other KK-compliant approach in the PDF       #
# --------------------------------------------------------------------------- #

@dataclass
class MeasurementModelResult:
    n_rc: int
    R: np.ndarray
    tau: np.ndarray
    Z_model: np.ndarray
    residuals: np.ndarray
    residual_rms: float

    def summary_lines(self) -> list:
        return [
            "Measurement model (Voigt circuit)",
            f"RC elements     : {self.n_rc}",
            f"residual RMS    : {self.residual_rms:.4f} %",
        ]


def measurement_model(f, Z, n_rc=10, tau_extend=1.0):
    """
    Fit a series of n_rc RC elements (a Voigt circuit) to the data — the
    "measurement model" approach to KK validation described in the PDF.

    Returns a MeasurementModelResult.
    """
    from .kramers_kronig import kramers_kronig_test
    kk = kramers_kronig_test(f, Z, n_per_decade=5)
    return MeasurementModelResult(
        n_rc=kk.n_rc, R=kk.R, tau=kk.tau, Z_model=kk.Z_model,
        residuals=kk.residuals, residual_rms=kk.rms,
    )


# --------------------------------------------------------------------------- #
# direct Kramers-Kronig integral relations                                     #
# --------------------------------------------------------------------------- #

def kk_integral_relations(f, Z, n_rc=20, n_extrap=400):
    """
    Evaluate the direct Kramers-Kronig integral relations:

        Z''(ω) = −(2ω/π) ∫₀^∞ [Z'(x) − Z'(ω)]/(x² − ω²) dx
        Z'(ω)  = Z'(∞) + (2/π) ∫₀^∞ [x Z''(x) − ω Z''(ω)]/(x² − ω²) dx

    The integrals run over 0 → ∞, so the data are first represented by a
    non-negative Voigt measurement model (well-conditioned and KK-consistent
    by construction) evaluated on an extended frequency grid; the integrals
    are then computed with the removable singularity at x = ω avoided.

    Note: this direct transform is numerically delicate and most reliable for
    spectra well-approximated by RC elements; for CPE / Warburg-tailed data
    prefer :func:`lin_kk` or :func:`measurement_model`.

    Returns ``(omega, Z'_kk, Z''_kk, Z'_data, Z''_data)``.
    """
    from scipy.optimize import nnls
    f = np.asarray(f, dtype=float)
    Z = np.asarray(Z, dtype=complex)
    order = np.argsort(f)
    f = f[order]
    Z = Z[order]
    omega = 2.0 * np.pi * f

    # non-negative Voigt fit (well-conditioned extrapolation basis)
    tau_min = 1.0 / omega.max() / 10.0
    tau_max = 1.0 / omega.min() * 10.0
    tau = np.logspace(np.log10(tau_min), np.log10(tau_max), n_rc)
    A = 1.0 / (1.0 + 1j * np.outer(omega, tau))          # (N, n_rc)
    X = np.hstack([np.ones((len(f), 1)), A.real])
    Xi = np.hstack([np.zeros((len(f), 1)), A.imag])
    Xfull = np.vstack([X, Xi])
    y = np.concatenate([Z.real, Z.imag])
    x = nnls(Xfull, y)[0]
    R0 = x[0]
    Rk = x[1:]

    # extended evaluation grid
    f_ext = np.logspace(np.log10(f.min()) - 3, np.log10(f.max()) + 3, n_extrap)
    omega_ext = 2.0 * np.pi * f_ext
    Z_ext = np.full_like(f_ext, R0 + 0j, dtype=complex)
    for R, t in zip(Rk, tau):
        Z_ext = Z_ext + R / (1.0 + 1j * omega_ext * t)
    Zp_ext = Z_ext.real
    Zpp_ext = Z_ext.imag

    Zp_ref = np.interp(omega, omega_ext, Zp_ext)
    Zpp_ref = np.interp(omega, omega_ext, Zpp_ext)

    Zp_kk = np.empty_like(omega, dtype=float)
    Zpp_kk = np.empty_like(omega, dtype=float)
    x = omega_ext

    for i, w in enumerate(omega):
        keep = np.abs(x - w) / w > 1e-4
        if not keep.any():
            Zp_kk[i] = Zp_ref[i]
            Zpp_kk[i] = Zpp_ref[i]
            continue
        xk = x[keep]

        num = (Zp_ext[keep] - Zp_ref[i]) / (xk ** 2 - w ** 2)
        Zpp_kk[i] = -(2.0 * w / np.pi) * np.trapezoid(num, xk)

        num2 = (xk * Zpp_ext[keep] - w * Zpp_ref[i]) / (xk ** 2 - w ** 2)
        Zp_kk[i] = Zp_ext[-1] + (2.0 / np.pi) * np.trapezoid(num2, xk)

    return omega, Zp_kk, Zpp_kk, Z.real, Z.imag


# --------------------------------------------------------------------------- #
# instrument file readers (from the PDF's preprocessing section)               #
# --------------------------------------------------------------------------- #

INSTRUMENTS = [
    "ZPlot (.z)", "Gamry (.DTA)", "Parstat (.txt)", "BioLogic (.mpt)",
    "Autolab (comma-delimited)", "CH Instruments (.txt)",
    "VersaStudio (.PAR)", "PowerSuite (.txt)", "Auto-detect",
]


def _read_delimited(path, delim, cols, skip_until=None, ncols_min=4,
                    encoding="utf-8", errors="replace"):
    """Generic tabular reader: collect numeric rows, take columns ``cols``
    = (freq_col, zre_col, zim_col) [0-based]."""
    f_list, z_list = [], []
    active = skip_until is None
    with open(path, "r", encoding=encoding, errors=errors) as fh:
        for line in fh:
            if skip_until is not None:
                if not active:
                    if skip_until in line:
                        active = True
                    continue
            parts = line.strip().split(delim)
            if len(parts) < ncols_min:
                continue
            try:
                freq = float(parts[cols[0]])
                zre = float(parts[cols[1]])
                zim = float(parts[cols[2]])
            except (ValueError, IndexError):
                continue
            if freq <= 0:
                continue
            f_list.append(freq)
            z_list.append(zre + 1j * zim)
    if not f_list:
        raise ValueError("No impedance data found in file.")
    return np.array(f_list), np.array(z_list)


def read_zplot(path):
    """Read a Scribner ZPlot ``.z`` file (tab-separated: point, freq, Z', Z'')."""
    return _read_delimited(path, "\t", (1, 2, 3))


def read_gamry(path):
    """Read a Gamry ``.DTA`` file (ZCURVE table; columns Pt, Time, Freq,
    Zreal, Zimag, ...)."""
    return _read_delimited(path, "\t", (2, 3, 4), skip_until="ZCURVE",
                           encoding="ISO-8859-1")


def read_parstat(path):
    """Read a Parstat ``.txt`` file (tab-separated: freq, Z', Z'')."""
    return _read_delimited(path, "\t", (0, 1, 2), ncols_min=3)


def read_biologic(path):
    """Read a BioLogic EC-Lab ``.mpt`` file: locate the ``freq/Hz``,
    ``Re(Z)/Ohm`` and ``-Im(Z)/Ohm`` columns from the header."""
    f_list, z_list = [], []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()
    # find the header row and column indices
    freq_col = re_col = im_col = None
    data_started = False
    for line in lines:
        if "freq/Hz" in line or ("freq" in line.lower() and "hz" in line.lower()):
            parts = line.strip().split("\t")
            freq_col = next((i for i, p in enumerate(parts)
                             if "freq" in p.lower()), None)
            re_col = next((i for i, p in enumerate(parts)
                           if "re(z)" in p.lower() or p.lower() == "re(z)/ohm"
                           or "re(z)" in p.lower()), None)
            im_col = next((i for i, p in enumerate(parts)
                           if "-im(z)" in p.lower() or "im(z)" in p.lower()
                           or "-im(z)/ohm" in p.lower()), None)
            data_started = True
            continue
        if not data_started:
            continue
        parts = line.strip().split("\t")
        if freq_col is None or len(parts) <= max(freq_col, re_col or 0, im_col or 0):
            continue
        try:
            freq = float(parts[freq_col])
            zre = float(parts[re_col])
            zim = float(parts[im_col])
        except (ValueError, IndexError, TypeError):
            continue
        if freq <= 0:
            continue
        f_list.append(freq)
        z_list.append(zre + 1j * zim)
    if not f_list:
        # fall back to a generic tab parse (cols 0, 1, 2)
        return _read_delimited(path, "\t", (0, 1, 2))
    return np.array(f_list), np.array(z_list)


def read_ch_instruments(path):
    """Read a CH Instruments ``.txt`` file (comma-delimited)."""
    return _read_delimited(path, ",", (0, 1, 2), ncols_min=3)


def read_autolab(path):
    """Read an Autolab comma-delimited file."""
    return _read_delimited(path, ",", (0, 1, 2), ncols_min=3)


def read_versastudio(path):
    """Read a VersaStudio ``.PAR`` file."""
    return _read_delimited(path, "\t", (0, 1, 2), ncols_min=3)


def read_powersuite(path):
    """Read a PowerSuite ``.txt`` file."""
    return _read_delimited(path, "\t", (0, 1, 2), ncols_min=3)


_READERS = {
    "ZPlot (.z)": read_zplot,
    "Gamry (.DTA)": read_gamry,
    "Parstat (.txt)": read_parstat,
    "BioLogic (.mpt)": read_biologic,
    "CH Instruments (.txt)": read_ch_instruments,
    "Autolab (comma-delimited)": read_autolab,
    "VersaStudio (.PAR)": read_versastudio,
    "PowerSuite (.txt)": read_powersuite,
}


def read_file(path, instrument=None):
    """Read an impedance file; ``instrument`` selects the format (or use
    'Auto-detect' / None to try the generic parser)."""
    from .data import parse_impedance_text
    if instrument and instrument in _READERS:
        f, Z = _READERS[instrument](path)
        return f, Z
    # fall back to the generic parser
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        data = parse_impedance_text(fh.read())
    return data.frequency, data.Z
