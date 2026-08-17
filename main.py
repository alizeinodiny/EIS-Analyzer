"""
EIS Analyzer — a comprehensive Electrochemical Impedance Spectroscopy
analysis and equivalent-circuit fitting desktop application.

Run with:  python3 main.py

Features
--------
* Load impedance data (CSV / TSV / whitespace) with automatic or manual
  column assignment (Z'-Z'' or |Z|-phase input).
* Generate synthetic data for any circuit, or load built-in demo datasets.
* Build equivalent circuits with a palette (R, C, L, Q, W, Wo, Ws, G) and a
  free-form circuit string; auto-indexed parameters.
* Edit / fix parameters and run complex nonlinear least-squares fitting
  (unit, modulus or proportional weighting; automatic covariance & AIC/BIC).
* Visualisation: Nyquist, Bode, residuals, plus DRT and Kramers-Kronig plots.
* Kramers-Kronig (Voigt measurement model) compliance test.
* Distribution of Relaxation Times with automatic or manual regularisation.
* Export: CSV, publication PNG figures and a self-contained HTML report.
"""

import os
import re
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

import numpy as np
import matplotlib
if not os.environ.get("MPLBACKEND"):
    matplotlib.use("TkAgg")   # overridable via MPLBACKEND for headless use
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg, NavigationToolbar2Tk)

# locate the package (same directory as this script)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eis import (  # noqa: E402
    ELEMENT_ORDER, ELEMENTS,
    Circuit, CircuitError, parse_circuit,
    parse_impedance_text, save_impedance,
    fit_circuit, WEIGHT_MODES,
    kramers_kronig_test,
    compute_drt,
    simulate, demo_datasets, DEMO_DATASETS,
    draw_schematic,
    CIRCUIT_LIBRARY, LIBRARY_CATEGORIES,
    auto_fit,
    equivalent_capacitance,
    clean_spectrum,
    peak_analysis, bayesian_ci, bht_quality,
    drt_report_text, drt_report_sections,
    RBF_TYPES, DATA_USE_MODES, INDUCTANCE_MODES, LAMBDA_METHODS,
)
from eis.pylib import (  # noqa: E402
    lin_kk, measurement_model, kk_integral_relations,
    crop_frequencies, ignore_below_x, read_file, INSTRUMENTS, rmse,
)
from eis.report import (  # noqa: E402
    write_csv, write_html_report, write_docx_report,
    write_pdf_report, write_excel,
)

# --------------------------------------------------------------------------- #
# small helpers                                                                #
# --------------------------------------------------------------------------- #


def fmt_sci(v, digits=4):
    """Format a float in compact scientific notation."""
    if v is None:
        return ""
    v = float(v)
    if not np.isfinite(v):
        return "—"
    if v == 0:
        return "0"
    return f"{v:.{digits - 1}e}"


def parse_float(s):
    try:
        return float(str(s).strip().replace(",", "."))
    except (ValueError, AttributeError):
        return None


def slider_to_lambda(v):
    """Map the 0–100 DRT slider to a logarithmic λ (0 -> auto)."""
    if v <= 0:
        return None
    return 10.0 ** (-8.0 + 10.0 * v / 100.0)


def _tree_to_string(node):
    """Serialize a parsed circuit tree back to a circuit string."""
    if node[0] == "elem":
        return f"{node[1]}{node[2]}"
    if node[0] == "series":
        return "-".join(_tree_to_string(c) for c in node[1])
    if node[0] == "parallel":
        return "(" + "/".join(_tree_to_string(c) for c in node[1]) + ")"
    return "?"


PYLIB_REFERENCE_TEXT = """\
PyLib — algorithms & equations from the impedance.py documentation
(Murbach et al., JOSS 5 (2020) 2349; doi:10.21105/joss.02349).

LIN-KK VALIDATION  (Schönleber et al., Electrochim. Acta 131, 20-27 (2014))
-----------------------------------------------------------------------------
Model:        Z(ω) = R_Ohm + Σ_{k=1..M} R_k / (1 + j·ω·τ_k)

Time constants (logarithmically distributed, not fitted):
    τ₁ = 1/ω_max,  τ_M = 1/ω_min,
    τ_k = 10^( log(τ_min) + (k−1)/(M−1) · log(τ_max/τ_min) )

Over/under-fitting measure (ratio of positive to negative resistor mass):
    μ = 1 − Σ_{R_k<0} |R_k| / Σ_{R_k≥0} |R_k|

Algorithm: M is increased (from 3 up to max_M) until μ < c (default c = 0.85);
if c = None, the manual mode fits exactly max_M RC elements.  The coefficients
R_Ohm, R_k are found by linear regression (pseudo-inverse of the design
matrix A), fitting the real, imaginary, or both components (fit_type).

MEASUREMENT MODEL (Voigt circuit)
-----------------------------------------------------------------------------
A series of RC elements R_0 - (R_1|C_1) - (R_2|C_2) - … is fitted to the data;
because the Voigt circuit is Kramers-Kronig compliant by construction, the
relative residuals measure the data's consistency with the KK relations.

KRAMERS-KRONIG INTEGRAL RELATIONS
-----------------------------------------------------------------------------
    Z''(ω) = −(2ω/π) ∫₀^∞ [Z'(x) − Z'(ω)] / (x² − ω²) dx
    Z'(ω)  = Z'(∞) + (2/π) ∫₀^∞ [x·Z''(x) − ω·Z''(ω)] / (x² − ω²) dx

PREPROCESSING
-----------------------------------------------------------------------------
    cropFrequencies(f, Z, freqmin, freqmax)  trim to a frequency window
    ignoreBelowX(f, Z)                       keep Z'' < 0 (first quadrant)
Instrument readers: readZPlot, readGamry, readParstat, readBioLogic,
readAutolab, readCHInstruments, readVersaStudio, readPowerSuite, readFile.

FITTING
-----------------------------------------------------------------------------
Objective (uniform weighting, fit real & imaginary simultaneously):
    χ² = Σ_n [Z'_data(ω_n) − Z'_model(ω_n)]² + [Z''_data(ω_n) − Z''_model(ω_n)]²
    RMSE(a, b) = sqrt( (1/N) Σ (a−b)² )

CIRCUIT ELEMENTS
-----------------------------------------------------------------------------
    R   Z = R                              C   Z = 1/(C·j2πf)
    L   Z = L·j2πf                         La  Z = L·(j2πf)^α
    CPE Z = 1/(Q·(j2πf)^α)                 W   Z = A_W/√(2πf)·(1−j)
    Wo  Z = Z₀/√(jωτ)·coth(√(jωτ))         Ws  Z = Z₀/√(jωτ)·tanh(√(jωτ))
    G   Z = R_G/√(1 + j2πf·t_G)            Gs  Z = R_G/√(1+j2πf·t_G)·tanh(φ·√(1+j2πf·t_G))
    K   Z = R/(1 + jωτ_k)                  T   porous electrode (Paasch et al. 1993)
    p (parallel)  Z = 1/(1/Z₁ + 1/Z₂ + …)  s (series)  Z = Z₁ + Z₂ + …
"""


# --------------------------------------------------------------------------- #
# plotting functions (kept separate for testability)                          #
# --------------------------------------------------------------------------- #


def autoscale_tight(ax, margin=0.05):
    """Autoscale the axes tightly to the data, leaving only a small margin
    (a fraction of the data range) around it.  ``margin`` replaces
    matplotlib's default 5% autoscale padding and is applied consistently on
    linear and log axes."""
    ax.set_xmargin(margin)
    ax.set_ymargin(margin)
    ax.relim()
    ax.autoscale_view(scalex=True, scaley=True)


def plot_nyquist(ax, freq, Z, Zmodel=None, label="data", equal_aspect=True):
    ax.plot(Z.real, -Z.imag, "o", ms=4, color="#1f77b4",
            markerfacecolor="none", label=label, zorder=3)
    if Zmodel is not None:
        ax.plot(Zmodel.real, -Zmodel.imag, "-", color="#d62728", lw=1.4,
                label="fit", zorder=2)
    ax.set_xlabel("Z' (Ω)")
    ax.set_ylabel("−Z'' (Ω)")
    ax.set_title("Nyquist plot")
    ax.axhline(0, color="0.6", lw=0.7)
    ax.axvline(0, color="0.6", lw=0.7)
    if equal_aspect:
        ax.set_aspect("equal", adjustable="datalim")
    else:
        ax.set_aspect("auto")
    ax.grid(True, alpha=0.3)
    if len(Z) > 1:
        ax.legend(loc="best", fontsize=8)


def plot_bode(ax_mag, ax_phase, freq, Z, Zmodel=None):
    mag = np.abs(Z)
    ph = np.degrees(np.angle(Z))
    ax_mag.loglog(freq, mag, "o", ms=4, color="#1f77b4",
                  markerfacecolor="none", label="data")
    ax_phase.semilogx(freq, ph, "o", ms=4, color="#1f77b4",
                      markerfacecolor="none", label="data")
    if Zmodel is not None:
        mm = np.abs(Zmodel)
        pm = np.degrees(np.angle(Zmodel))
        ax_mag.loglog(freq, mm, "-", color="#d62728", lw=1.4, label="fit")
        ax_phase.semilogx(freq, pm, "-", color="#d62728", lw=1.4, label="fit")
    ax_mag.set_ylabel("|Z| (Ω)")
    ax_mag.set_title("Bode plot")
    ax_mag.grid(True, which="both", alpha=0.3)
    ax_phase.set_xlabel("Frequency (Hz)")
    ax_phase.set_ylabel("Phase (°)")
    ax_phase.grid(True, which="both", alpha=0.3)
    ax_mag.legend(loc="best", fontsize=8)


def plot_residuals(ax, freq, fit_result):
    fr = fit_result
    rel_re = 100.0 * fr.residuals.real / np.abs(fr.Z_data)
    rel_im = 100.0 * fr.residuals.imag / np.abs(fr.Z_data)
    ax.semilogx(freq, rel_re, "o-", ms=4, color="#1f77b4", label="ΔZ' / |Z|")
    ax.semilogx(freq, rel_im, "s-", ms=4, color="#d62728", label="ΔZ'' / |Z|")
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Relative residual (%)")
    ax.set_title("Fit residuals")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="best", fontsize=8)


def plot_kk(ax, freq, kk_result):
    kk = kk_result
    ax.semilogx(freq, kk.rel_real, "o-", ms=4, color="#1f77b4",
                label="|ΔZ'| / |Z|")
    ax.semilogx(freq, kk.rel_imag, "s-", ms=4, color="#d62728",
                label="|ΔZ''| / |Z|")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Relative residual (%)")
    ax.set_title("Kramers-Kronig test residuals")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="best", fontsize=8)


def plot_lin_kk(ax, freq, Z, lin_kk_result, equal_aspect=True):
    """Nyquist view of data vs. the lin-KK model, plus residual subplot."""
    r = lin_kk_result
    ax.plot(Z.real, -Z.imag, "s", ms=4, color="#1f77b4",
            markerfacecolor="none", label="data", zorder=3)
    ax.plot(r.Z_fit.real, -r.Z_fit.imag, "-", color="#d62728", lw=1.4,
            label="Lin-KK model", zorder=2)
    ax.set_xlabel("Z' (Ω)")
    ax.set_ylabel("−Z'' (Ω)")
    ax.set_title(f"Lin-KK fit  (M = {r.M}, μ = {r.mu:.3f})")
    ax.axhline(0, color="0.6", lw=0.7)
    ax.axvline(0, color="0.6", lw=0.7)
    if equal_aspect:
        ax.set_aspect("equal", adjustable="datalim")
    else:
        ax.set_aspect("auto")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)


def plot_lin_kk_residuals(ax, freq, lin_kk_result):
    """Lin-KK relative residuals (Re and Im, as % of |Z|) vs frequency."""
    r = lin_kk_result
    ax.semilogx(freq, 100.0 * r.res_real, "o-", ms=4, color="#1f77b4",
                label="ΔZ' / |Z|")
    ax.semilogx(freq, 100.0 * r.res_imag, "s-", ms=4, color="#d62728",
                label="ΔZ'' / |Z|")
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Residual (% of |Z|)")
    ax.set_title(f"Lin-KK residuals  (M = {r.M}, μ = {r.mu:.3f})")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="best", fontsize=8)


def plot_drt(ax, drt_result, x_mode="ln τ"):
    d = drt_result
    if x_mode == "log₁₀ τ":
        x = d.ln_tau / np.log(10.0)
        xlabel = "log₁₀ τ   (τ in s)"
    elif x_mode == "log₁₀ f (f=1/2πτ)":
        x = np.log10(d.frequency)
        xlabel = "log₁₀ f   (f = 1/(2πτ), Hz)"
    else:  # default "ln τ"
        x = d.ln_tau
        xlabel = "ln τ   (τ in s)"
    ax.plot(x, d.gamma, "-", color="#2ca02c", lw=1.6)
    if len(d.peaks):
        ax.plot(x[d.peaks], d.gamma[d.peaks], "o", ms=6,
                color="#d62728", zorder=5, label="peaks")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("γ  (Ω)")
    ax.set_title(f"Distribution of Relaxation Times  (λ = {d.lam:.3g})")
    ax.grid(True, alpha=0.3)
    if len(d.peaks):
        ax.legend(loc="best", fontsize=8)


def plot_drt_spectrum(ax, drt_result, x_mode="ln τ", credible=None,
                      peaks=None):
    """DRT spectrum γ(τ) with optional credible band and peak-fit overlay."""
    d = drt_result
    if x_mode == "log₁₀ τ":
        x = d.ln_tau / np.log(10.0)
        xlabel = "log₁₀ τ   (τ in s)"
    elif x_mode == "log₁₀ f (f=1/2πτ)":
        x = np.log10(d.frequency)
        xlabel = "log₁₀ f   (f = 1/(2πτ), Hz)"
    else:
        x = d.ln_tau
        xlabel = "ln τ   (τ in s)"
    if credible is not None:
        ax.fill_between(x, d.gamma - credible, d.gamma + credible,
                        color="#2ca02c", alpha=0.25, lw=0,
                        label="1σ credible")
    ax.plot(x, d.gamma, "-", color="#2ca02c", lw=1.8, label="γ(τ)")
    if peaks is not None and len(peaks.peaks):
        ax.plot(peaks.tau_fit / np.log(10.0) if x_mode == "log₁₀ τ"
                else (np.log10(1 / (2 * np.pi * np.exp(peaks.tau_fit)))
                      if x_mode.startswith("log₁₀ f") else peaks.tau_fit),
                peaks.gamma_fit, "--", color="#d62728", lw=1.4,
                label="Gaussian fit")
    if len(d.peaks):
        ax.plot(x[d.peaks], d.gamma[d.peaks], "o", ms=6,
                color="#d62728", zorder=5, label="peaks")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("γ  (Ω)")
    ax.set_title("Distribution of Relaxation Times"
                 f"  ({d.rbf}, λ = {d.lam:.3g})")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)


def plot_drt_nyquist(ax, freq, Z, drt_result, label="data"):
    """Nyquist plot of the data with the DRT reconstruction overlaid."""
    ax.plot(Z.real, -Z.imag, "o", ms=4, color="#1f77b4", label=label)
    Zm = drt_result.Z_model
    ax.plot(Zm.real, -Zm.imag, "-", color="#2ca02c", lw=1.8,
            label="DRT model")
    ax.set_xlabel("Z′  (Ω)")
    ax.set_ylabel("−Z″  (Ω)")
    ax.set_title("Fitted Nyquist (DRT reconstruction)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)


def plot_drt_bht(ax, drt_result, bht_result):
    """Bayesian Hilbert-transform residual plot (real & imaginary vs f)."""
    f = drt_result.measured_frequency
    ax.semilogx(f, bht_result.residual_re, "o", ms=4, color="#1f77b4",
                label="ΔZ′")
    ax.semilogx(f, bht_result.residual_im, "s", ms=4, color="#d62728",
                label="ΔZ″")
    ax.axhline(0, color="k", lw=0.8)
    ax.axhline(bht_result.sigma, color="k", ls=":", lw=0.8)
    ax.axhline(-bht_result.sigma, color="k", ls=":", lw=0.8)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("residual (Ω)")
    ax.set_title("Bayesian Hilbert Transform residuals"
                 f"  (S3σ = {bht_result.S3:.3f})")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(loc="best", fontsize=8)


DRT_REFERENCE_TEXT = """\
DISTRIBUTION OF RELAXATION TIMES — reference

Model
-----
  Z(f) = R∞ + j·ω·L₀ + ∫ γ(log τ) / (1 + j·2π·f·τ) d(log τ)

  γ(log τ) ≥ 0 is the distribution of relaxation times (Ω per ln τ);
  ∫ γ d(log τ) = R_p is the total polarisation resistance.

Tikhonov (ridge) regularisation
-------------------------------
  min  ‖A·x − b‖²  +  λ²·‖L·x‖²

  A    : discretisation matrix (RBF or piecewise-linear basis),
  x    : coefficients (γ on the grid + R∞ and optionally L₀),
  b    : measured impedance (Re and/or Im parts),
  L    : 1st- or 2nd-derivative smoothing matrix,
  λ    : regularisation parameter.

Discretisation bases (RBF, radial basis functions)
--------------------------------------------------
  Gaussian              exp(−½(r/μ)²)
  C2 Matérn             (1+√3·r/μ) exp(−√3·r/μ)
  C4 Matérn             (1+√5·r/μ+5r²/3μ²) exp(−√5·r/μ)
  C6 Matérn             (1+√7·r/μ+14r²/5μ²+7√7·r³/15μ³) exp(−√7·r/μ)
  Inverse Quadratic     1/(1+(r/μ)²)
  Inverse Multiquadric  1/√(1+(r/μ)²)
  Cauchy                1/(1+(r/μ)²)
  PWL (piecewise linear): hat functions (tent basis)

  μ = shape × (grid spacing); the shape factor (FWHM coefficient) defaults
  to 0.5.

Choice of the regularisation parameter λ
----------------------------------------
  L-curve   : corner of max curvature of (log ‖Ax−b‖, log ‖Lx‖)
  GCV       : generalised cross-validation
  mGCV      : modified GCV (stability factor)
  k-fold CV : k-fold cross-validation
  Custom    : user-specified λ

Inductance handling
-------------------
  Fitting w/o Inductance : assume purely capacitive behaviour
  Fitting with Inductance : add a lumped series inductance j·ω·L₀
  Discard Inductive Data  : remove high-frequency points with −Z″ < 0

Peak analysis
-------------
  Each peak is fitted with a (skewed) Gaussian on the log₁₀ τ axis:
    γ = H · exp(−½ ((log₁₀τ − X)·(1 − sign(log₁₀τ − X)·S) / W)²)
  H height, X centre, W width (decades), S skewness.
  Peak area (resistance) = H·W·√(2π)·ln(10).

Bayesian credible intervals
---------------------------
  The posterior covariance is approximated by the Laplace approximation
  σ²·(AᵀA + λ²LᵀL)⁻¹, giving a 1-σ credible band on γ(τ).

Bayesian Hilbert Transform (data-quality) scores
------------------------------------------------
  S₁σ, S₂σ, S₃σ : fraction of |residuals| within 1σ / 2σ / 3σ
  Sμ             : mean |residual| / σ
  S_HD           : Hellinger distance vs Gaussian reference
  S_JSD          : Jensen-Shannon divergence vs Gaussian reference

References
----------
  Z. Wang et al., "DRTtools: Freely Accessible Distribution of Relaxation
  Times Analysis for EIS", ACS Electrochemistry 1, 2680–2689 (2025).
  C. Plank et al., "A review on the distribution of relaxation times
  analysis...", J. Power Sources 594 (2024) 233845.
  T. H. Wan et al., Electrochim. Acta 184, 483–499 (2015).
  F. Ciucci & C. Chen, Electrochim. Acta 167, 439–454 (2015).
"""


# --------------------------------------------------------------------------- #
# parameter table (Treeview with editable values + fix toggle)                #
# --------------------------------------------------------------------------- #


class ParameterTable(ttk.Frame):
    def __init__(self, master, on_change=None):
        super().__init__(master)
        self.on_change = on_change
        self._rows = []          # list of dict(name, value, unit, fixed, bounds, default)

        cols = ("param", "value", "unit", "fix")
        self.tree = ttk.Treeview(self, columns=cols, show="headings",
                                 height=8, selectmode="browse")
        self.tree.heading("param", text="Parameter")
        self.tree.heading("value", text="Value")
        self.tree.heading("unit", text="Unit")
        self.tree.heading("fix", text="Fix")
        self.tree.column("param", width=90, anchor="w")
        self.tree.column("value", width=130, anchor="e")
        self.tree.column("unit", width=80, anchor="w")
        self.tree.column("fix", width=45, anchor="center")

        vsb = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)

        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

        self.tree.bind("<Double-1>", self._on_double_click)
        self.tree.bind("<Button-1>", self._on_click)

    # -- population --------------------------------------------------------- #
    def set_circuit(self, circuit: Circuit, keep_values=None):
        """Populate the table from a parsed circuit."""
        keep = keep_values or {}
        self._rows = []
        self.tree.delete(*self.tree.get_children())
        for m in circuit.metadata():
            name = m["name"]
            val = keep.get(name, m["default"])
            row = {
                "name": name, "value": val, "unit": m["units"],
                "fixed": False, "bounds": m["bounds"],
                "default": m["default"],
            }
            self._rows.append(row)
            self.tree.insert("", "end", iid=name,
                             values=(name, fmt_sci(val), m["units"], ""))
        if self.on_change:
            self.on_change()

    def update_values_from(self, values: dict):
        for row in self._rows:
            if row["name"] in values:
                row["value"] = values[row["name"]]
        self.refresh()

    def refresh(self):
        for row in self._rows:
            mark = "✓" if row["fixed"] else ""
            self.tree.item(row["name"],
                           values=(row["name"], fmt_sci(row["value"]),
                                   row["unit"], mark))

    # -- access ------------------------------------------------------------- #
    def values(self) -> dict:
        return {r["name"]: r["value"] for r in self._rows}

    def fixed_names(self) -> list:
        return [r["name"] for r in self._rows if r["fixed"]]

    def bounds(self) -> dict:
        return {r["name"]: r["bounds"] for r in self._rows}

    def parameter_names(self) -> list:
        return [r["name"] for r in self._rows]

    def get_row(self, name):
        for r in self._rows:
            if r["name"] == name:
                return r
        return None

    # -- editing ------------------------------------------------------------ #
    def _on_click(self, event):
        region = self.tree.identify("region", event.x, event.y)
        if region != "cell":
            return
        col = self.tree.identify_column(event.x)
        iid = self.tree.identify_row(event.y)
        if not iid:
            return
        if col == "#4":  # fix column
            row = self.get_row(iid)
            if row:
                row["fixed"] = not row["fixed"]
                self.refresh()
                if self.on_change:
                    self.on_change()

    def _on_double_click(self, event):
        region = self.tree.identify("region", event.x, event.y)
        col = self.tree.identify_column(event.x)
        iid = self.tree.identify_row(event.y)
        if region != "cell" or not iid or col != "#2":
            return
        row = self.get_row(iid)
        if not row:
            return
        new = simpledialog.askfloat(
            "Edit parameter", f"Value for {row['name']} ({row['unit']}):",
            initialvalue=row["value"], parent=self)
        if new is not None:
            row["value"] = new
            self.refresh()
            if self.on_change:
                self.on_change()


# --------------------------------------------------------------------------- #
# fit-results table (value ± error, relative error, unit)                     #
# --------------------------------------------------------------------------- #


class FitTable(ttk.Frame):
    """Read-only table of fitted parameters with uncertainties."""

    def __init__(self, master):
        super().__init__(master)
        cols = ("param", "value", "error", "relerr", "unit")
        self.tree = ttk.Treeview(self, columns=cols, show="headings",
                                 height=10, selectmode="browse")
        for c, txt, w, anchor in (
                ("param", "Parameter", 90, "w"),
                ("value", "Value", 120, "e"),
                ("error", "± σ", 110, "e"),
                ("relerr", "Rel. err (%)", 95, "e"),
                ("unit", "Unit", 90, "w")):
            self.tree.heading(c, text=txt)
            self.tree.column(c, width=w, anchor=anchor)
        vsb = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

    def clear(self):
        self.tree.delete(*self.tree.get_children())

    def set_fit(self, fit, units):
        """Populate from a FitResult; ``units`` maps param name -> unit."""
        self.clear()
        for i, nm in enumerate(fit.parameter_names):
            v = fit.values[i]
            s = fit.std_errors[i]
            rel = fit.relative_errors[i]
            u = units.get(nm, "")
            if s > 0 and np.isfinite(s):
                self.tree.insert("", "end",
                                 values=(nm, f"{v:.6e}", f"{s:.3e}",
                                         f"{rel:.2f}", u))
            else:
                self.tree.insert("", "end",
                                 values=(nm, f"{v:.6e}", "—",
                                         "—" if not np.isfinite(rel) else f"{rel:.2f}",
                                         u))


def derived_quantities(fit):
    """Derived quantities from a fit (effective capacitance, RC time
    constants).  Returns a list of (label, value, unit)."""
    p = dict(zip(fit.parameter_names, fit.values))
    derived = []
    # CPE -> effective capacitance (Brug), paired with same-index R
    for nm in list(p):
        if nm.startswith("Q"):
            idx = nm[1:]
            rname, nname = "R" + idx, "n" + idx
            if rname in p and nname in p:
                ceff = equivalent_capacitance(p[nm], p[nname], p[rname])
                if ceff is not None:
                    derived.append((f"C_eff ({nm} ∥ {rname})", ceff, "F"))
        elif nm.startswith("R"):
            idx = nm[1:]
            cname = "C" + idx
            if cname in p:
                derived.append((f"τ ({nm} · {cname})", p[nm] * p[cname], "s"))
    return derived


# --------------------------------------------------------------------------- #
# main application                                                             #
# --------------------------------------------------------------------------- #


class EISApp(tk.Tk):
    PLOT_TYPES = ["Nyquist", "Bode", "Residuals", "Kramers-Kronig", "DRT",
                  "Lin-KK", "Schematic"]

    def __init__(self):
        super().__init__()
        self.title("EIS Analyzer — Electrochemical Impedance Spectroscopy")
        self.geometry("1280x820")
        self.minsize(980, 640)

        # ---- application state ------------------------------------------- #
        self.data = None            # ImpedanceData
        self.frequency = None       # working frequency
        self.Z = None               # working impedance
        self.raw_frequency = None   # original (unprocessed) frequency
        self.raw_Z = None           # original (unprocessed) impedance
        self.preprocess_mode = tk.StringVar(value="default")
        self.pp_sigma = tk.DoubleVar(value=4.0)
        self.pp_summary = tk.StringVar(value="no preprocessing")
        self.circuit = None         # Circuit
        self.circuit_text = tk.StringVar(value="R0-Q1/R1-W1")
        self.fit = None             # FitResult
        self.kk = None              # KKResult
        self.drt = None             # DRTResult
        self.autofit = None         # AutoFitResult
        self.lin_kk = None          # LinKKResult (PyLib)
        self.pylib_log = []         # list of PyLib operation records
        self.plot_type = tk.StringVar(value="Nyquist")
        self.drt_lam = tk.DoubleVar(value=0.0)   # 0 => auto
        self.drt_order = tk.IntVar(value=2)
        self.drt_nonneg = tk.BooleanVar(value=False)
        self.drt_x_mode = tk.StringVar(value="ln τ")
        # ---- DRT analysis (full DRTtools-style feature set) ------------ #
        self.drt_rbf = tk.StringVar(value="Gaussian")
        self.drt_shape = tk.DoubleVar(value=0.5)
        self.drt_data_use = tk.StringVar(value="Combined Re-Im")
        self.drt_inductance = tk.StringVar(value="Fitting w/o Inductance")
        self.drt_lambda_method = tk.StringVar(value="GCV")
        self.drt_n_peaks = tk.IntVar(value=2)
        self.drt_peaks = None       # PeakResult
        self.drt_bht = None         # BHTResult
        self.drt_credible = None    # credible band (ndarray)
        self.weight_mode = tk.StringVar(value="modulus")
        self.autoscale = tk.BooleanVar(value=True)
        self._worker = None         # background thread
        self._busy = False
        self._note = ""             # transient note shown atop the report

        self._build_menu()
        self._build_toolbar()
        self._build_body()
        self._build_statusbar()

        # matplotlib figure
        self.figure = Figure(figsize=(6.5, 5.0), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.plot_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.plot_frame)
        self.toolbar.update()
        self.canvas.mpl_connect("motion_notify_event", self._on_hover)

        # load a demo spectrum to start
        self._set_demo("Randles cell (R + Q/R + W)")

    # ------------------------------------------------------------------ #
    # UI construction                                                     #
    # ------------------------------------------------------------------ #
    def _build_menu(self):
        menubar = tk.Menu(self)

        m_file = tk.Menu(menubar, tearoff=0)
        m_file.add_command(label="Load data…", accelerator="Ctrl+O",
                           command=self.load_file)
        m_file.add_command(label="Paste data…", command=self.paste_data)
        m_file.add_command(label="Save data…", command=self.save_file)
        m_file.add_separator()
        m_demo = tk.Menu(m_file, tearoff=0)
        for name in demo_datasets():
            m_demo.add_command(label=name,
                               command=lambda n=name: self._set_demo(n))
        m_file.add_cascade(label="Load demo dataset", menu=m_demo)
        m_file.add_command(label="Simulate data…", command=self.simulate_dialog)
        m_file.add_separator()
        m_file.add_command(label="Export CSV…", command=self.export_csv)
        m_file.add_command(label="Export figures (PNG)…",
                           command=self.export_figures)
        m_file.add_command(label="Export report…", command=self.export_report)
        m_file.add_command(label="Report (PyLib)…",
                           command=self.export_pylib_report)
        m_file.add_command(label="Report (DRT)…",
                           command=self.export_drt_report)
        m_file.add_command(label="Export Excel workbook…",
                           command=self.export_excel)
        m_file.add_separator()
        m_file.add_command(label="Quit", command=self.quit)
        menubar.add_cascade(label="File", menu=m_file)

        m_circ = tk.Menu(menubar, tearoff=0)
        m_circ.add_command(label="Circuit library…",
                           command=self.open_library)
        m_circ.add_command(label="Graphical editor…",
                           command=self.open_editor)
        m_circ.add_separator()
        m_circ.add_command(label="Parse circuit", command=self.parse_circuit_cmd)
        m_circ.add_command(label="Auto initial values", command=self.auto_guess)
        menubar.add_cascade(label="Circuit", menu=m_circ)

        m_fit = tk.Menu(menubar, tearoff=0)
        m_fit.add_command(label="Run fit  (F5)", command=self.run_fit)
        m_fit.add_command(label="Clear fit", command=self.clear_fit)
        m_fit.add_separator()
        m_fit.add_command(label="Automatic model selection…",
                          command=self.open_autofit)
        menubar.add_cascade(label="Fit", menu=m_fit)

        m_ana = tk.Menu(menubar, tearoff=0)
        m_ana.add_command(label="Kramers-Kronig test", command=self.run_kk)
        m_ana.add_command(label="Compute DRT", command=self.run_drt)
        menubar.add_cascade(label="Analysis", menu=m_ana)

        m_help = tk.Menu(menubar, tearoff=0)
        m_help.add_command(label="Circuit syntax…", command=self.show_syntax_help)
        m_help.add_command(label="About", command=self.show_about)
        menubar.add_cascade(label="Help", menu=m_help)

        self.config(menu=menubar)
        self.bind_all("<Control-o>", lambda e: self.load_file())
        self.bind_all("<F5>", lambda e: self.run_fit())

    def _build_toolbar(self):
        bar = ttk.Frame(self, padding=(6, 4))
        bar.pack(side="top", fill="x")

        def btn(text, cmd, tip=""):
            b = ttk.Button(bar, text=text, command=cmd)
            b.pack(side="left", padx=2)
            if tip:
                self._tooltip(b, tip)
            return b

        btn("Load…", self.load_file, "Load impedance data")
        btn("Demo", self._demo_menu, "Load a demo dataset")
        btn("Simulate", self.simulate_dialog, "Generate synthetic data")
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y",
                                                   padx=6)
        btn("Library", self.open_library, "Browse the circuit library")
        btn("Editor", self.open_editor, "Build a circuit graphically")
        btn("Guess", self.auto_guess, "Automatic initial values")
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y",
                                                   padx=6)
        btn("Fit", self.run_fit, "Run nonlinear fit")
        btn("Auto-fit", self.open_autofit, "Automatic model selection")
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y",
                                                   padx=6)
        btn("KK test", self.run_kk, "Kramers-Kronig test")
        btn("DRT", self.run_drt, "Distribution of relaxation times")
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y",
                                                   padx=6)
        btn("Report", self.export_report,
            "Export report (HTML / Word / PDF + Excel)")
        btn("PyLib report", self.export_pylib_report,
            "Export the PyLib report (equations, operations, method, graphs)")
        btn("DRT report", self.export_drt_report,
            "Export the DRT report (spectrum, fitted Nyquist/Bode, tables)")

    def _demo_menu(self):
        m = tk.Menu(self, tearoff=0)
        for name in demo_datasets():
            m.add_command(label=name, command=lambda n=name: self._set_demo(n))
        try:
            m.tk_popup(self.winfo_pointerx(), self.winfo_pointery())
        finally:
            m.grab_release()

    def _build_body(self):
        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.pack(fill="both", expand=True)

        # ---------------- left panel ---------------- #
        left = ttk.Frame(paned, padding=(8, 6), width=380)
        paned.add(left, weight=0)

        # data info
        info = ttk.LabelFrame(left, text="Data", padding=(8, 6))
        info.pack(fill="x", pady=(0, 6))
        self.lbl_data = ttk.Label(info, text="No data loaded", justify="left")
        self.lbl_data.pack(anchor="w")

        # ---- preprocessing ------------------------------------------------- #
        pp = ttk.LabelFrame(left, text="Preprocessing (before fitting)",
                            padding=(8, 6))
        pp.pack(fill="x", pady=(0, 6))
        for mode, label in (("default", "Default (no change)"),
                            ("remove", "Remove outliers (delete points)"),
                            ("correct", "Correct outliers (restore to data path)")):
            ttk.Radiobutton(pp, text=label, variable=self.preprocess_mode,
                            value=mode).pack(anchor="w")
        prow = ttk.Frame(pp)
        prow.pack(fill="x", pady=(4, 0))
        ttk.Label(prow, text="Sensitivity (σ):").pack(side="left")
        ttk.Spinbox(prow, from_=1.0, to=10.0, increment=0.5,
                    textvariable=self.pp_sigma, width=5).pack(side="left",
                                                              padx=4)
        ttk.Button(prow, text="Apply", command=self.apply_preprocessing).pack(
            side="right")
        self.lbl_pp = ttk.Label(pp, textvariable=self.pp_summary,
                                foreground="#555")
        self.lbl_pp.pack(anchor="w", pady=(4, 0))

        # circuit
        circ = ttk.LabelFrame(left, text="Equivalent circuit", padding=(8, 6))
        circ.pack(fill="x", pady=(0, 6))
        row = ttk.Frame(circ)
        row.pack(fill="x")
        self.entry_circuit = ttk.Entry(row, textvariable=self.circuit_text)
        self.entry_circuit.pack(side="left", fill="x", expand=True)
        self.entry_circuit.bind("<Return>", lambda e: self.parse_circuit_cmd())
        ttk.Button(row, text="Parse", command=self.parse_circuit_cmd
                   ).pack(side="left", padx=(4, 0))

        # palette
        pal = ttk.Frame(circ)
        pal.pack(fill="x", pady=(6, 0))
        ttk.Label(pal, text="Insert:").pack(side="left")
        for sym in ELEMENT_ORDER:
            ttk.Button(pal, text=sym, width=3,
                       command=lambda s=sym: self._insert_element(s)
                       ).pack(side="left", padx=1)
        ttk.Label(circ, text="Series = '-'   Parallel = '/'   group = ( )",
                  foreground="#666").pack(anchor="w", pady=(4, 0))

        # parameters
        par = ttk.LabelFrame(left, text="Parameters (double-click value to edit)",
                             padding=(6, 6))
        par.pack(fill="both", expand=True, pady=(0, 6))
        self.param_table = ParameterTable(par, on_change=self._schedule_plot)
        self.param_table.pack(fill="both", expand=True)

        # fit controls
        fitf = ttk.LabelFrame(left, text="Fitting", padding=(8, 6))
        fitf.pack(fill="x")
        g = ttk.Frame(fitf)
        g.pack(fill="x")
        ttk.Label(g, text="Weight:").pack(side="left")
        wcombo = ttk.Combobox(g, textvariable=self.weight_mode,
                              values=list(WEIGHT_MODES), width=10,
                              state="readonly")
        wcombo.pack(side="left", padx=4)
        self.btn_fit = ttk.Button(g, text="▶ Run fit", command=self.run_fit)
        self.btn_fit.pack(side="right")

        # ---------------- right panel ---------------- #
        right = ttk.Frame(paned, padding=(6, 6))
        paned.add(right, weight=1)

        # plot controls
        ctrl = ttk.Frame(right)
        ctrl.pack(fill="x", pady=(0, 4))
        ttk.Label(ctrl, text="Plot:").pack(side="left")
        for pt in self.PLOT_TYPES:
            ttk.Radiobutton(ctrl, text=pt, variable=self.plot_type,
                            value=pt, command=self._schedule_plot
                            ).pack(side="left", padx=4)
        ttk.Separator(ctrl, orient="vertical").pack(side="left", fill="y",
                                                    padx=6)
        ttk.Checkbutton(ctrl, text="Autoscale", variable=self.autoscale,
                        command=self._schedule_plot).pack(side="left", padx=4)

        # DRT extra controls (enabled for the DRT plot)
        drtc = ttk.Frame(right)
        drtc.pack(fill="x", pady=(0, 4))
        ttk.Label(drtc, text="DRT λ (0 = auto):").pack(side="left")
        self.lam_scale = ttk.Scale(drtc, from_=0, to=100,
                                   command=self._on_lam_slide)
        self.lam_scale.pack(side="left", fill="x", expand=True, padx=6)
        ttk.Label(drtc, text="Order:").pack(side="left")
        ttk.Combobox(drtc, textvariable=self.drt_order, values=[1, 2],
                     width=3, state="readonly").pack(side="left", padx=3)
        ttk.Checkbutton(drtc, text="γ ≥ 0", variable=self.drt_nonneg,
                        command=self._schedule_plot).pack(side="left", padx=4)
        ttk.Separator(drtc, orient="vertical").pack(side="left", fill="y",
                                                    padx=6)
        ttk.Label(drtc, text="X axis:").pack(side="left")
        ttk.Combobox(drtc, textvariable=self.drt_x_mode,
                     values=["ln τ", "log₁₀ τ", "log₁₀ f (f=1/2πτ)"],
                     width=16, state="readonly").pack(side="left", padx=3)
        self.drt_x_mode.trace_add("write",
                                  lambda *a: self._schedule_plot())

        # vertical split: plot on top, report notebook on the bottom
        vpaned = ttk.PanedWindow(right, orient="vertical")
        vpaned.pack(fill="both", expand=True)

        self.plot_frame = ttk.Frame(vpaned)
        vpaned.add(self.plot_frame, weight=3)

        # ---- report notebook ------------------------------------------- #
        self.report_book = ttk.Notebook(vpaned)
        vpaned.add(self.report_book, weight=2)

        # Report tab (text)
        rep_frame = ttk.Frame(self.report_book)
        self.report_book.add(rep_frame, text="Report")
        self.txt_results = tk.Text(rep_frame, wrap="none",
                                   font=("Courier", 9), state="disabled")
        self.txt_results.pack(side="left", fill="both", expand=True)
        rvsb = ttk.Scrollbar(rep_frame, orient="vertical",
                             command=self.txt_results.yview)
        rvsb.pack(side="right", fill="y")
        self.txt_results.configure(yscrollcommand=rvsb.set)

        # Fit table tab
        ft_frame = ttk.Frame(self.report_book)
        self.report_book.add(ft_frame, text="Fit table")
        self.fit_table = FitTable(ft_frame)
        self.fit_table.pack(fill="both", expand=True)

        # Schematic tab
        sch_frame = ttk.Frame(self.report_book)
        self.report_book.add(sch_frame, text="Schematic")
        self.schematic_fig = Figure(figsize=(4.6, 2.6), dpi=100)
        self.schematic_canvas = FigureCanvasTkAgg(self.schematic_fig,
                                                  master=sch_frame)
        self.schematic_canvas.get_tk_widget().pack(fill="both", expand=True)

        # PyLib tab
        self._build_pylib_tab()

        # DRT tab (full DRTtools-style analysis + report)
        self._build_drt_tab()

    def _build_statusbar(self):
        self.status = ttk.Label(self, text="Ready", anchor="w",
                                relief="sunken", padding=(6, 2))
        self.status.pack(side="bottom", fill="x")

    def _tooltip(self, widget, text):
        def on_enter(e):
            self._tip = tk.Toplevel(self)
            self._tip.wm_overrideredirect(True)
            self._tip.wm_geometry(f"+{e.x_root + 12}+{e.y_root + 16}")
            tk.Label(self._tip, text=text, relief="solid", borderwidth=1,
                     bg="#ffffe0", padx=4, pady=2).pack()

        def on_leave(e):
            if hasattr(self, "_tip"):
                self._tip.destroy()
                del self._tip

        widget.bind("<Enter>", on_enter)
        widget.bind("<Leave>", on_leave)

    # ------------------------------------------------------------------ #
    # logging / report / status                                           #
    # ------------------------------------------------------------------ #
    def set_status(self, text):
        self.status.config(text=text)

    def _set_note(self, text):
        self._note = text
        self.refresh_report()

    def log(self, text):
        """Backwards-compatible alias: set the report text directly."""
        self.txt_results.configure(state="normal")
        self.txt_results.delete("1.0", "end")
        self.txt_results.insert("end", text)
        self.txt_results.configure(state="disabled")

    def _fit_statistics_lines(self, fit):
        rel_rms_pct = 100.0 * fit.rms
        if rel_rms_pct < 1.0:
            verdict = "Excellent"
        elif rel_rms_pct < 3.0:
            verdict = "Good"
        elif rel_rms_pct < 10.0:
            verdict = "Fair"
        else:
            verdict = "Poor"
        return [
            "Statistics:",
            f"  data points       : {fit.n_points}",
            f"  free parameters   : {fit.n_free}",
            f"  SSE (weighted)    : {fit.chi2:.6g}",
            f"  reduced chi^2     : {fit.red_chi2:.6g}",
            f"  RMS residual      : {fit.rms:.6g}",
            f"  relative RMS      : {rel_rms_pct:.3f} %",
            f"  goodness of fit   : {verdict}",
            f"  AIC               : {fit.aic:.6g}",
            f"  BIC               : {fit.bic:.6g}",
            f"  converged         : {fit.success}",
            f"  function evals    : {fit.nfev}",
        ]

    def _fit_parameter_lines(self, fit, units):
        lines = ["Parameters  (value ± 1σ, relative error):"]
        for i, nm in enumerate(fit.parameter_names):
            v, s, rel = fit.values[i], fit.std_errors[i], fit.relative_errors[i]
            u = units.get(nm, "")
            flag = "  [fixed]" if fit.fixed[i] else ""
            if s > 0 and np.isfinite(s):
                lines.append(f"  {nm:<8} = {v: .6e} ± {s:.3e}  "
                             f"({rel:.2f} %)  {u}{flag}")
            else:
                lines.append(f"  {nm:<8} = {v: .6e}  {u}{flag}")
        return lines

    def _assemble_report(self):
        lines = []
        if getattr(self, "_note", ""):
            lines += [self._note, ""]

        # ---- data ----
        if self.Z is not None:
            src = self.data if isinstance(self.data, str) else "data"
            lines += [
                "DATA",
                f"  source       : {src}",
                f"  points       : {len(self.frequency)}",
                f"  freq range   : {self.frequency.min():.4g} – "
                f"{self.frequency.max():.4g} Hz",
                f"  preprocessing: {self.pp_summary.get()}",
                "",
            ]

        # ---- fit ----
        if self.fit is not None:
            fit = self.fit
            units = self.circuit.units() if self.circuit else {}
            lines += [
                "EQUIVALENT-CIRCUIT FIT",
                f"  circuit    : {fit.circuit_text}",
                f"  weighting  : {fit.weights_mode}",
                "",
            ]
            lines += self._fit_statistics_lines(fit)
            lines += [""]
            lines += self._fit_parameter_lines(fit, units)
            dq = derived_quantities(fit)
            if dq:
                lines += ["", "Derived quantities:"]
                for label, val, u in dq:
                    lines.append(f"  {label:<22} = {val:.6e}  {u}")
            lines += [""]
        elif self.circuit is not None:
            lines += [
                "EQUIVALENT-CIRCUIT FIT",
                f"  circuit    : {self.circuit.text}",
                "  (no fit yet — press Run fit or Auto-fit)",
                "",
            ]

        # ---- KK ----
        if self.kk is not None:
            lines += [""]
            lines += self.kk.summary_lines()
            lines += [""]

        # ---- DRT ----
        if self.drt is not None:
            lines += [""]
            lines += self.drt.summary_lines()
            lines += [""]

        # ---- auto-fit ----
        if self.autofit is not None:
            lines += [""]
            lines += self.autofit.ranking_lines()
            lines += [""]

        # ---- Lin-KK (PyLib) ----
        if self.lin_kk is not None:
            lines += [""]
            lines += self.lin_kk.summary_lines()
            lines += [""]

        return "\n".join(lines) if lines else "Load data to begin."

    def refresh_report(self):
        """Regenerate the full report, fit table and schematic."""
        self.txt_results.configure(state="normal")
        self.txt_results.delete("1.0", "end")
        self.txt_results.insert("end", self._assemble_report())
        self.txt_results.configure(state="disabled")

        # fit table
        if self.fit is not None and self.circuit is not None:
            self.fit_table.set_fit(self.fit, self.circuit.units())
        else:
            self.fit_table.clear()

        # schematic (both the tab and the main "Schematic" plot reuse it)
        self._update_schematic()

    def _update_schematic(self):
        """Render the current circuit schematic into the schematic tab."""
        self.schematic_fig.clear()
        ax = self.schematic_fig.add_subplot(111)
        if self.circuit is None:
            ax.text(0.5, 0.5, "No circuit parsed", ha="center",
                    va="center", transform=ax.transAxes)
            ax.axis("off")
        else:
            values = self.param_table.values() if self.param_table._rows else None
            draw_schematic(ax, self.circuit.tree, values=values,
                           title=self.circuit.text)
        self.schematic_fig.tight_layout()
        try:
            self.schematic_canvas.draw()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ #
    # PyLib tab (algorithms/equations from the uploaded impedance.py PDF) #
    # ------------------------------------------------------------------ #
    def _build_pylib_tab(self):
        frame = ttk.Frame(self.report_book)
        self.report_book.add(frame, text="PyLib")
        self.pylib_book = ttk.Notebook(frame)
        self.pylib_book.pack(fill="both", expand=True)

        # ---- Report (equations + operations + method + graphs) -------- #
        rep = ttk.Frame(self.pylib_book)
        self.pylib_book.add(rep, text="Report")
        self.pylib_report_text = tk.Text(rep, wrap="word",
                                         font=("Courier", 9),
                                         state="disabled")
        self.pylib_report_text.pack(side="left", fill="both", expand=True,
                                    padx=6, pady=6)
        rvsb = ttk.Scrollbar(rep, orient="vertical",
                             command=self.pylib_report_text.yview)
        rvsb.pack(side="right", fill="y")
        self.pylib_report_text.configure(yscrollcommand=rvsb.set)
        # figures panel (right side of the report tab)
        rfig = ttk.Frame(rep)
        rfig.pack(side="right", fill="y", padx=(0, 6), pady=6)
        self.pylib_report_fig = Figure(figsize=(4.6, 5.6), dpi=100)
        self.pylib_report_canvas = FigureCanvasTkAgg(self.pylib_report_fig,
                                                     master=rfig)
        self.pylib_report_canvas.get_tk_widget().pack(fill="both", expand=True)

        # ---- Lin-KK -------------------------------------------------- #
        lk = ttk.Frame(self.pylib_book)
        self.pylib_book.add(lk, text="Lin-KK validation")

        opts = ttk.LabelFrame(lk, text="Lin-KK parameters (Schönleber et al. 2014)",
                              padding=(8, 6))
        opts.pack(fill="x", padx=6, pady=6)
        g = ttk.Frame(opts)
        g.pack(fill="x")
        ttk.Label(g, text="cutoff c:").grid(row=0, column=0, sticky="w")
        self.lk_c = tk.DoubleVar(value=0.85)
        ttk.Entry(g, textvariable=self.lk_c, width=6).grid(row=0, column=1,
                                                            padx=4)
        self.lk_auto = tk.BooleanVar(value=True)
        ttk.Checkbutton(g, text="auto (μ < c)", variable=self.lk_auto,
                        command=self._lk_toggle_c).grid(row=0, column=2, padx=6)
        ttk.Label(g, text="max_M:").grid(row=0, column=3, sticky="w")
        self.lk_maxM = tk.IntVar(value=50)
        ttk.Spinbox(g, from_=3, to=200, textvariable=self.lk_maxM,
                    width=5).grid(row=0, column=4, padx=4)
        ttk.Label(g, text="fit type:").grid(row=0, column=5, sticky="w",
                                            padx=(10, 0))
        self.lk_fit_type = tk.StringVar(value="complex")
        ttk.Combobox(g, textvariable=self.lk_fit_type,
                     values=["real", "imag", "complex"], width=8,
                     state="readonly").grid(row=0, column=6, padx=4)
        self.lk_add_cap = tk.BooleanVar(value=False)
        ttk.Checkbutton(g, text="add series C", variable=self.lk_add_cap
                        ).grid(row=0, column=7, padx=6)
        self.btn_lkk = ttk.Button(g, text="▶ Run Lin-KK", command=self._pylib_run_lin_kk)
        self.btn_lkk.grid(row=0, column=8, padx=10)

        body = ttk.PanedWindow(lk, orient="horizontal")
        body.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        left = ttk.Frame(body)
        body.add(left, weight=1)
        self.lk_fig = Figure(figsize=(4.2, 3.2), dpi=100)
        self.lk_canvas = FigureCanvasTkAgg(self.lk_fig, master=left)
        self.lk_canvas.get_tk_widget().pack(fill="both", expand=True)
        right = ttk.Frame(body)
        body.add(right, weight=1)
        self.lk_text = tk.Text(right, wrap="none", font=("Courier", 9),
                               state="disabled")
        self.lk_text.pack(side="left", fill="both", expand=True)
        lsv = ttk.Scrollbar(right, orient="vertical",
                            command=self.lk_text.yview)
        lsv.pack(side="right", fill="y")
        self.lk_text.configure(yscrollcommand=lsv.set)

        # ---- Preprocessing ------------------------------------------- #
        pp = ttk.Frame(self.pylib_book)
        self.pylib_book.add(pp, text="Preprocessing")
        ttk.Label(pp, text="Preprocessing operations from the impedance.py "
                           "documentation (applied to the working data).",
                  foreground="#444", justify="left").pack(anchor="w", padx=8,
                                                          pady=(8, 4))
        c1 = ttk.LabelFrame(pp, text="cropFrequencies", padding=(8, 6))
        c1.pack(fill="x", padx=8, pady=4)
        r1 = ttk.Frame(c1)
        r1.pack(fill="x")
        ttk.Label(r1, text="freqmin (Hz):").pack(side="left")
        self.crop_min = tk.DoubleVar(value=0.0)
        ttk.Entry(r1, textvariable=self.crop_min, width=10).pack(side="left",
                                                                 padx=4)
        ttk.Label(r1, text="freqmax (Hz, 0 = none):").pack(side="left")
        self.crop_max = tk.DoubleVar(value=0.0)
        ttk.Entry(r1, textvariable=self.crop_max, width=10).pack(side="left",
                                                                 padx=4)
        ttk.Button(r1, text="Apply crop", command=self._pylib_crop
                   ).pack(side="left", padx=10)

        c2 = ttk.LabelFrame(pp, text="ignoreBelowX", padding=(8, 6))
        c2.pack(fill="x", padx=8, pady=4)
        ttk.Label(c2, text="Trim all points below the x-axis "
                           "(keep Z'' < 0, first quadrant)."
                  ).pack(side="left")
        ttk.Button(c2, text="Apply", command=self._pylib_ignore_below_x
                   ).pack(side="right")

        # ---- Instrument files ---------------------------------------- #
        inst = ttk.Frame(self.pylib_book)
        self.pylib_book.add(inst, text="Instrument files")
        ttk.Label(inst, text="Read instrument files using the readers from the "
                             "impedance.py documentation.",
                  foreground="#444", justify="left").pack(anchor="w", padx=8,
                                                          pady=(8, 4))
        r = ttk.Frame(inst)
        r.pack(fill="x", padx=8, pady=4)
        ttk.Label(r, text="Instrument:").pack(side="left")
        self.inst_var = tk.StringVar(value="Auto-detect")
        ttk.Combobox(r, textvariable=self.inst_var, values=INSTRUMENTS,
                     width=24, state="readonly").pack(side="left", padx=6)
        ttk.Button(r, text="Load file…", command=self._pylib_load_instrument
                   ).pack(side="left", padx=6)
        ttk.Label(inst, text="Supported: ZPlot (.z), Gamry (.DTA), Parstat, "
                             "BioLogic (.mpt), Autolab, CH Instruments, "
                             "VersaStudio (.PAR), PowerSuite.",
                  foreground="#666", wraplength=560, justify="left").pack(
            anchor="w", padx=8, pady=4)

        # ---- Reference (equations) ----------------------------------- #
        ref = ttk.Frame(self.pylib_book)
        self.pylib_book.add(ref, text="Reference")
        txt = tk.Text(ref, wrap="word", font=("Courier", 9), state="disabled")
        txt.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        rsb = ttk.Scrollbar(ref, orient="vertical", command=txt.yview)
        rsb.pack(side="right", fill="y")
        txt.configure(yscrollcommand=rsb.set)
        txt.insert("end", PYLIB_REFERENCE_TEXT)
        txt.configure(state="disabled")

    # ------------------------------------------------------------------ #
    # DRT tab (full DRTtools-style analysis)                               #
    # ------------------------------------------------------------------ #
    def _build_drt_tab(self):
        frame = ttk.Frame(self.report_book)
        self.report_book.add(frame, text="DRT")
        self.drt_book = ttk.Notebook(frame)
        self.drt_book.pack(fill="both", expand=True)

        # ---- Report sub-tab ------------------------------------------ #
        rep = ttk.Frame(self.drt_book)
        self.drt_book.add(rep, text="Report")
        self.drt_report_text = tk.Text(rep, wrap="word",
                                       font=("Courier", 9),
                                       state="disabled")
        self.drt_report_text.pack(side="left", fill="both", expand=True,
                                  padx=6, pady=6)
        dvsb = ttk.Scrollbar(rep, orient="vertical",
                             command=self.drt_report_text.yview)
        dvsb.pack(side="right", fill="y")
        self.drt_report_text.configure(yscrollcommand=dvsb.set)
        rfig = ttk.Frame(rep)
        rfig.pack(side="right", fill="y", padx=(0, 6), pady=6)
        self.drt_report_fig = Figure(figsize=(4.6, 5.8), dpi=100)
        self.drt_report_canvas = FigureCanvasTkAgg(self.drt_report_fig,
                                                   master=rfig)
        self.drt_report_canvas.get_tk_widget().pack(fill="both", expand=True)

        # ---- Analysis sub-tab ---------------------------------------- #
        an = ttk.Frame(self.drt_book)
        self.drt_book.add(an, text="Analysis")
        opts = ttk.LabelFrame(an, text="DRT deconvolution parameters",
                              padding=(8, 6))
        opts.pack(fill="x", padx=6, pady=6)
        g = ttk.Frame(opts)
        g.pack(fill="x")
        r = 0
        ttk.Label(g, text="discretisation:").grid(row=r, column=0, sticky="w")
        ttk.Combobox(g, textvariable=self.drt_rbf, values=RBF_TYPES, width=20,
                     state="readonly").grid(row=r, column=1, padx=4)
        ttk.Label(g, text="shape factor:").grid(row=r, column=2, sticky="w",
                                                padx=(10, 0))
        ttk.Entry(g, textvariable=self.drt_shape, width=6).grid(row=r,
                                                                column=3,
                                                                padx=4)
        ttk.Label(g, text="data:").grid(row=r, column=4, sticky="w",
                                        padx=(10, 0))
        ttk.Combobox(g, textvariable=self.drt_data_use, values=DATA_USE_MODES,
                     width=14, state="readonly").grid(row=r, column=5, padx=4)
        r += 1
        ttk.Label(g, text="inductance:").grid(row=r, column=0, sticky="w")
        ttk.Combobox(g, textvariable=self.drt_inductance,
                     values=INDUCTANCE_MODES, width=20,
                     state="readonly").grid(row=r, column=1, padx=4)
        ttk.Label(g, text="λ method:").grid(row=r, column=2, sticky="w",
                                            padx=(10, 0))
        ttk.Combobox(g, textvariable=self.drt_lambda_method,
                     values=LAMBDA_METHODS, width=10,
                     state="readonly").grid(row=r, column=3, padx=4)
        ttk.Label(g, text="λ (Custom):").grid(row=r, column=4, sticky="w",
                                              padx=(10, 0))
        self.drt_custom_lam = tk.StringVar(value="")
        ttk.Entry(g, textvariable=self.drt_custom_lam, width=8).grid(
            row=r, column=5, padx=4)
        r += 1
        ttk.Label(g, text="derivative order:").grid(row=r, column=0,
                                                    sticky="w")
        ttk.Combobox(g, textvariable=self.drt_order, values=[1, 2], width=3,
                     state="readonly").grid(row=r, column=1, padx=4,
                                            sticky="w")
        ttk.Checkbutton(g, text="γ ≥ 0", variable=self.drt_nonneg
                        ).grid(row=r, column=2, padx=(10, 0), sticky="w")
        ttk.Label(g, text="peaks (Gaussian fit):").grid(row=r, column=3,
                                                        sticky="w",
                                                        padx=(10, 0))
        ttk.Spinbox(g, from_=0, to=10, textvariable=self.drt_n_peaks,
                    width=3).grid(row=r, column=4, padx=4, sticky="w")
        ttk.Button(g, text="▶ Run DRT analysis",
                   command=self._drt_run_analysis).grid(row=r, column=5,
                                                        padx=10)

        body = ttk.PanedWindow(an, orient="horizontal")
        body.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        left = ttk.Frame(body)
        body.add(left, weight=1)
        self.drt_fig = Figure(figsize=(4.4, 3.4), dpi=100)
        self.drt_canvas = FigureCanvasTkAgg(self.drt_fig, master=left)
        self.drt_canvas.get_tk_widget().pack(fill="both", expand=True)
        right = ttk.Frame(body)
        body.add(right, weight=1)
        self.drt_text = tk.Text(right, wrap="none", font=("Courier", 9),
                                state="disabled")
        self.drt_text.pack(side="left", fill="both", expand=True)
        dts = ttk.Scrollbar(right, orient="vertical",
                            command=self.drt_text.yview)
        dts.pack(side="right", fill="y")
        self.drt_text.configure(yscrollcommand=dts.set)

        # ---- Reference sub-tab --------------------------------------- #
        ref = ttk.Frame(self.drt_book)
        self.drt_book.add(ref, text="Reference")
        txt = tk.Text(ref, wrap="word", font=("Courier", 9), state="disabled")
        txt.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        rsb = ttk.Scrollbar(ref, orient="vertical", command=txt.yview)
        rsb.pack(side="right", fill="y")
        txt.configure(yscrollcommand=rsb.set)
        txt.insert("end", DRT_REFERENCE_TEXT)
        txt.configure(state="disabled")

    def _drt_run_analysis(self):
        if self.Z is None:
            messagebox.showinfo("DRT", "Load data first.")
            return
        freq, Z = self.frequency, self.Z
        rbf = self.drt_rbf.get()
        shape = float(self.drt_shape.get())
        data_use = self.drt_data_use.get()
        inductance = self.drt_inductance.get()
        order = int(self.drt_order.get())
        method = self.drt_lambda_method.get()
        nonneg = bool(self.drt_nonneg.get())
        n_peaks = int(self.drt_n_peaks.get())
        lam = None
        if method == "Custom":
            lam = parse_float(self.drt_custom_lam.get())
            if lam is None or lam <= 0:
                messagebox.showwarning(
                    "DRT", "Enter a positive λ for the Custom method.")
                return

        def job():
            d = compute_drt(freq, Z, rbf=rbf, shape=shape, data_use=data_use,
                            inductance=inductance, deriv_order=order,
                            lambda_method=method, lam=lam, nonneg=nonneg)
            ci = bayesian_ci(d)
            pk = peak_analysis(d, n_peaks=n_peaks) if n_peaks > 0 else None
            b = bht_quality(d)
            return d, ci, pk, b

        def done(res):
            self.drt, self.drt_credible, self.drt_peaks, self.drt_bht = res
            self._drt_show_analysis()
            self.plot_type.set("DRT")
            self.refresh_drt_report()
            self.refresh_report()
            self._schedule_plot()
            n = len(self.drt.peaks)
            self.set_status(f"DRT analysis complete (λ = {self.drt.lam:.3g}, "
                            f"{n} peak{'s' if n != 1 else ''})")

        self._run_async(job, done, "Computing DRT analysis…")

    def _drt_show_analysis(self):
        """Populate the analysis sub-tab text + figure."""
        d = self.drt
        lines = d.summary_lines() + [""]
        if self.drt_peaks is not None:
            lines += self.drt_peaks.summary_lines()
            lines += [""]
        if self.drt_bht is not None:
            lines += self.drt_bht.summary_lines()
        self.drt_text.configure(state="normal")
        self.drt_text.delete("1.0", "end")
        self.drt_text.insert("end", "\n".join(lines))
        self.drt_text.configure(state="disabled")

        self.drt_fig.clear()
        ax = self.drt_fig.add_subplot(111)
        plot_drt_spectrum(ax, d, x_mode=self.drt_x_mode.get(),
                          credible=self.drt_credible, peaks=self.drt_peaks)
        self.drt_fig.tight_layout()
        try:
            self.drt_canvas.draw()
        except Exception:  # noqa: BLE001
            pass

    # ---- DRT report ------------------------------------------------- #
    def _assemble_drt_report(self):
        """Full DRT report text (methods + results + quality)."""
        if self.drt is None:
            return ("No DRT computed yet.  Run the DRT analysis in the "
                    "DRT tab.")
        return drt_report_text(self.drt, peaks=self.drt_peaks,
                               bht=self.drt_bht)

    def _render_drt_report_figures(self):
        """Draw the DRT report figures (spectrum + Nyquist + BHT)."""
        self.drt_report_fig.clear()
        if self.drt is None:
            ax = self.drt_report_fig.add_subplot(111)
            ax.text(0.5, 0.5, "Run the DRT analysis to see figures",
                    ha="center", va="center", transform=ax.transAxes)
            ax.axis("off")
        else:
            gs = self.drt_report_fig.add_gridspec(3, 1, height_ratios=[1, 1, 1])
            ax1 = self.drt_report_fig.add_subplot(gs[0])
            plot_drt_spectrum(ax1, self.drt, x_mode=self.drt_x_mode.get(),
                              credible=self.drt_credible,
                              peaks=self.drt_peaks)
            ax2 = self.drt_report_fig.add_subplot(gs[1])
            plot_drt_nyquist(ax2, self.drt.measured_frequency, self.Z,
                             self.drt)
            ax3 = self.drt_report_fig.add_subplot(gs[2])
            if self.drt_bht is not None:
                plot_drt_bht(ax3, self.drt, self.drt_bht)
            else:
                ax3.axis("off")
        self.drt_report_fig.tight_layout()
        try:
            self.drt_report_canvas.draw()
        except Exception:  # noqa: BLE001
            pass

    def refresh_drt_report(self):
        """Refresh the in-tab DRT report (text + figures)."""
        if "drt_report_text" not in self.__dict__:
            return
        self.drt_report_text.configure(state="normal")
        self.drt_report_text.delete("1.0", "end")
        self.drt_report_text.insert("end", self._assemble_drt_report())
        self.drt_report_text.configure(state="disabled")
        self._render_drt_report_figures()

    def _drt_peak_table(self):
        if self.drt is None:
            return [["peak", "τ (s)", "f (Hz)", "γ (Ω)", "area (Ω)"]]
        return self.drt.peak_table()

    def _build_drt_report_sections(self):
        """Structured DRT report sections for export (HTML/Word/PDF)."""
        d = self.drt
        sections = []
        if d is None:
            return [{"heading": "DRT", "lines": ["No DRT computed."]}]
        sections += drt_report_sections(d, peaks=self.drt_peaks,
                                        bht=self.drt_bht)

        # peak analysis table
        if self.drt_peaks is not None:
            header = ["peak", "τ (s)", "f (Hz)", "area (Ω)",
                      "area_int (Ω)", "W (dec)", "H (Ω)"]
            rows = []
            for i, p in enumerate(self.drt_peaks.peaks, 1):
                rows.append([f"{i}", f"{p['τ (s)']:.5g}", f"{p['f (Hz)']:.5g}",
                             f"{p['area (Ω)']:.5g}",
                             f"{p['area_int (Ω)']:.5g}",
                             f"{p['W (dec)']:.4g}", f"{p['H (Ω)']:.5g}"])
            sections.append({"heading": "Peak analysis table",
                             "table": {"header": header, "rows": rows}})

        # figures
        figs = []
        fig1 = Figure(figsize=(6.5, 4.2), dpi=120)
        plot_drt_spectrum(fig1.add_subplot(111), d,
                          x_mode=self.drt_x_mode.get(),
                          credible=self.drt_credible, peaks=self.drt_peaks)
        figs.append(fig1)
        fig2 = Figure(figsize=(6.5, 4.2), dpi=120)
        plot_drt_nyquist(fig2.add_subplot(111), d.measured_frequency, self.Z,
                         d)
        figs.append(fig2)
        fig3 = Figure(figsize=(6.5, 4.2), dpi=120)
        plot_bode(fig3.add_subplot(211), fig3.add_subplot(212),
                  d.measured_frequency, self.Z, d.Z_model)
        figs.append(fig3)
        if self.drt_bht is not None:
            fig4 = Figure(figsize=(6.5, 3.2), dpi=120)
            plot_drt_bht(fig4.add_subplot(111), d, self.drt_bht)
            figs.append(fig4)
        sections.append({"heading": "DRT figures", "figures": figs})

        # equations reference
        sections.append({"heading": "DRT equations (reference)",
                         "lines": DRT_REFERENCE_TEXT.splitlines()[1:]})
        return sections

    def export_drt_report(self):
        """Export the DRT report in the chosen format (+ Excel)."""
        if self.Z is None:
            messagebox.showinfo("DRT report", "Load data first.")
            return
        if self.drt is None:
            messagebox.showinfo("DRT report",
                                "Run the DRT analysis first (DRT tab).")
            return
        fmt = self._choose_report_format()
        if not fmt:
            return
        exts = {"html": ".html", "docx": ".docx", "pdf": ".pdf"}
        ftypes = {"html": [("HTML", "*.html")],
                  "docx": [("Word document", "*.docx")],
                  "pdf": [("PDF", "*.pdf")]}
        path = filedialog.asksaveasfilename(
            defaultextension=exts[fmt], filetypes=ftypes[fmt],
            title="Save DRT report")
        if not path:
            return

        sections = self._build_drt_report_sections()
        title = "DRT Analysis Report"

        try:
            if fmt == "html":
                write_html_report(path, title, sections)
            elif fmt == "docx":
                write_docx_report(path, title, sections)
            else:
                write_pdf_report(path, title, sections)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Export error", str(e))
            return

        xlsx_path = os.path.splitext(path)[0] + ".xlsx"
        try:
            self._write_drt_workbook(xlsx_path)
        except Exception as e:  # noqa: BLE001
            messagebox.showwarning(
                "Excel export", f"DRT report written, but the Excel workbook "
                                f"could not be created:\n{e}")
            self.set_status(f"DRT report written to {path}")
            return

        self.set_status(f"DRT report written to {path} (+ {xlsx_path})")
        messagebox.showinfo(
            "Export", f"DRT report written to:\n{path}\n\n"
                      f"Excel workbook written to:\n{xlsx_path}")

    def _write_drt_workbook(self, path):
        """Excel workbook with the DRT distribution, peaks, fitted EIS, BHT."""
        d = self.drt
        # reuse the general workbook (includes the DRT sheet)
        self._write_workbook(path)
        try:
            from eis.report import _sheet
            from openpyxl import load_workbook
            wb = load_workbook(path)
            # fitted EIS sheet
            ws = _sheet(wb, "DRT fitted EIS")
            ws.append(["frequency_Hz", "Zre_data", "Zim_data",
                       "Zre_model", "Zim_model"])
            for i in range(len(d.measured_frequency)):
                ws.append([float(d.measured_frequency[i]),
                           float(self.Z.real[i]), float(self.Z.imag[i]),
                           float(d.Z_model.real[i]), float(d.Z_model.imag[i])])
            # peaks sheet
            if self.drt_peaks is not None:
                ws = _sheet(wb, "DRT peaks")
                ws.append(["peak", "tau_s", "frequency_Hz", "area_Ohm",
                           "area_int_Ohm", "W_dec", "H_Ohm", "skew"])
                for i, p in enumerate(self.drt_peaks.peaks, 1):
                    ws.append([i, float(p["τ (s)"]), float(p["f (Hz)"]),
                               float(p["area (Ω)"]),
                               float(p["area_int (Ω)"]),
                               float(p["W (dec)"]), float(p["H (Ω)"]),
                               float(p.get("skew S", 0.0))])
            # BHT scores sheet
            if self.drt_bht is not None:
                ws = _sheet(wb, "DRT BHT scores")
                b = self.drt_bht
                ws.append(["S1_sigma", b.S1])
                ws.append(["S2_sigma", b.S2])
                ws.append(["S3_sigma", b.S3])
                ws.append(["S_mu", b.Smu])
                ws.append(["S_HD", b.SHD])
                ws.append(["S_JSD", b.SJSD])
                ws.append(["passed", bool(b.passed)])
            wb.save(path)
        except Exception:  # noqa: BLE001
            pass  # the general workbook already carried the core DRT sheet

    def _lk_toggle_c(self):
        pass

    def _pylib_require_data(self):
        if self.Z is None:
            messagebox.showinfo("PyLib", "Load data first.")
            return False
        return True

    def _pylib_run_lin_kk(self):
        if not self._pylib_require_data():
            return
        c = self.lk_c.get() if self.lk_auto.get() else None
        max_M = int(self.lk_maxM.get())
        fit_type = self.lk_fit_type.get()
        add_cap = bool(self.lk_add_cap.get())
        freq, Z = self.frequency, self.Z

        def job():
            return lin_kk(freq, Z, c=c, max_M=max_M, fit_type=fit_type,
                          add_cap=add_cap)

        def done(res):
            self.lin_kk = res
            lines = res.summary_lines() + ["", "residual RMS (|ΔZ|/|Z|):",
                                           f"  mean = {res.residual_rms:.4f} %"]
            self.lk_text.configure(state="normal")
            self.lk_text.delete("1.0", "end")
            self.lk_text.insert("end", "\n".join(lines))
            self.lk_text.configure(state="disabled")
            # embedded Nyquist plot
            self.lk_fig.clear()
            lk_ax = self.lk_fig.add_subplot(111)
            plot_lin_kk(lk_ax, self.frequency, self.Z, res)
            self.lk_fig.tight_layout()
            try:
                self.lk_canvas.draw()
            except Exception:  # noqa: BLE001
                pass
            # log the operation for the PyLib report
            self._pylib_log_entry({
                "title": "Lin-KK validation",
                "params": [("cutoff c", c if c is not None else "None (manual)"),
                           ("max_M", max_M),
                           ("fit type", fit_type),
                           ("add series C", add_cap)],
                "lines": [f"M = {res.M}",
                          f"μ  = {res.mu:.4f}",
                          f"residual RMS = {res.residual_rms:.4f} %",
                          "verdict: " + ("VALID" if res.passed else "INVALID")],
            })
            self.refresh_report()
            self._schedule_plot()
            self.set_status(f"Lin-KK complete: M={res.M}, mu={res.mu:.3f}")

        self._run_async(job, done, "Running Lin-KK…")

    def _pylib_crop(self):
        if not self._pylib_require_data():
            return
        fmin = self.crop_min.get()
        fmax = self.crop_max.get() or None
        f, Z = crop_frequencies(self.frequency, self.Z, freqmin=fmin,
                                freqmax=fmax)
        if len(f) == 0:
            messagebox.showwarning("Preprocessing", "No points left after crop.")
            return
        self.frequency, self.Z = f, Z
        self.fit = self.kk = self.drt = self.autofit = self.lin_kk = None
        self._reset_drt_extra()
        self._note = f"PyLib: cropFrequencies(freqmin={fmin}, freqmax={fmax})"
        self._pylib_log_entry({
            "title": "cropFrequencies",
            "params": [("freqmin", fmin), ("freqmax", fmax or "none")],
            "lines": [f"{len(f)} points kept (of {len(self.raw_frequency)})"],
        })
        self._update_data_label()
        self.refresh_report()
        self._schedule_plot()

    def _pylib_ignore_below_x(self):
        if not self._pylib_require_data():
            return
        f, Z = ignore_below_x(self.frequency, self.Z)
        if len(f) == 0:
            messagebox.showwarning("Preprocessing", "No points left.")
            return
        self.frequency, self.Z = f, Z
        self.fit = self.kk = self.drt = self.autofit = self.lin_kk = None
        self._reset_drt_extra()
        self._note = "PyLib: ignoreBelowX (Z'' < 0 kept)"
        self._pylib_log_entry({
            "title": "ignoreBelowX",
            "params": [],
            "lines": [f"{len(f)} points kept (Z'' < 0, first quadrant)"],
        })
        self._update_data_label()
        self.refresh_report()
        self._schedule_plot()

    def _pylib_load_instrument(self):
        path = filedialog.askopenfilename(
            title="Load instrument file",
            filetypes=[("Impedance files",
                        "*.z *.DTA *.dta *.txt *.mpt *.PAR *.par *.csv *.dat"),
                       ("All files", "*.*")])
        if not path:
            return
        instrument = self.inst_var.get()
        if instrument == "Auto-detect":
            instrument = None
        try:
            f, Z = read_file(path, instrument=instrument)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Read error", str(e))
            return
        self._set_data(f, Z, os.path.basename(path))
        self._note = (f"PyLib: read_file({os.path.basename(path)}, "
                      f"instrument={instrument or 'auto'})")
        self._pylib_log_entry({
            "title": f"read_file ({instrument or 'auto-detect'})",
            "params": [("file", os.path.basename(path)),
                       ("instrument", instrument or "auto-detect"),
                       ("points", len(f))],
            "lines": [f"Loaded {len(f)} points from {os.path.basename(path)}"],
        })
        self.refresh_report()

    # ------------------------------------------------------------------ #
    # PyLib reporting (equations + operations + method + graphs)          #
    # ------------------------------------------------------------------ #
    def _pylib_log_entry(self, entry):
        """Append an operation record to the PyLib log (dict with keys
        'title', 'params' [(k,v)..], 'lines' [str..])."""
        self.pylib_log.append(entry)
        self.refresh_pylib_report()

    def _pylib_lin_kk_method_lines(self, res, params):
        """Detailed method-of-calculation for the Lin-KK test, with the
        user's actual data and parameters substituted in."""
        f = self.frequency
        Z = self.Z
        omega = 2.0 * np.pi * f
        omega_max = omega.max()
        omega_min = omega.min()
        tau_min = 1.0 / omega_max
        tau_max = 1.0 / omega_min
        lines = [
            "Method of calculation (Lin-KK, Schönleber et al. 2014)",
            "-------------------------------------------------------",
            f"Data: {len(f)} points, f ∈ [{f.min():.4g}, {f.max():.4g}] Hz",
            f"      ω ∈ [{omega_min:.4g}, {omega_max:.4g}] rad/s",
            "",
            "1. Model (KK-compliant by construction):",
            "      Z(ω) = R_Ohm + Σ_{k=1..M} R_k / (1 + j·ω·τ_k)",
            "",
            "2. Time constants (logarithmically spaced, NOT fitted):",
            f"      τ₁ = 1/ω_max = {tau_min:.4g} s",
            f"      τ_M = 1/ω_min = {tau_max:.4g} s",
            "      τ_k = 10^( log(τ_min) + (k−1)/(M−1) · log(τ_max/τ_min) )",
            f"      → M = {res.M} time constants from {tau_min:.4g} s to "
            f"{tau_max:.4g} s",
            "",
            "3. Linear regression: the coefficients R_Ohm and R_k are found by",
            "   solving the (over-determined) linear system A·x = b, where",
            "   column 0 of A is 1/|Z| (for R_Ohm) and column k is",
            f"   Re/Im of 1/(|Z|·(1+jωτ_k)).  fit_type = '{res.fit_type}'"
            + ("  (+ series C)" if res.add_cap else ""),
            f"      R_Ohm = {res.elements[0]:.6g} Ohm",
            f"      Σ R_k = {np.sum(res.elements[1:len(res.ts)+1]):.6g} Ohm",
            "",
            "4. Over/under-fitting measure:",
            "      μ = 1 − Σ_{R_k<0} |R_k| / Σ_{R_k≥0} |R_k|",
            f"      μ = {res.mu:.4f}" +
            (f"   (μ < c = {params.get('c')})" if params.get("c") else ""),
            "",
            "5. Validity (residual between data and KK-compliant model):",
            f"      residual RMS = {res.residual_rms:.4f} % of |Z|",
            f"      verdict      = {'VALID' if res.passed else 'INVALID'}",
        ]
        return lines

    def _pylib_tau_table(self, res):
        """A table of the fitted RC time constants and resistances."""
        ts = res.ts
        Rk = res.elements[1:len(ts) + 1]
        n_show = min(len(ts), 12)
        rows = [["k", "τ_k (s)", "R_k (Ω)"]]
        for i in range(n_show):
            rows.append([f"{i+1}", f"{ts[i]:.4g}", f"{Rk[i]:.6g}"])
        if len(ts) > n_show:
            rows.append(["…", "…", "…"])
        return rows

    def _assemble_pylib_report(self):
        """Full PyLib report text: equations + operations + method + results."""
        lines = []
        lines += ["PyLib REPORT — methods & equations applied to your data", ""]

        # ---- operations log ----
        lines += ["OPERATIONS PERFORMED",
                  "===================="]
        if not self.pylib_log:
            lines += ["(none yet — run an operation in the PyLib tab)", ""]
        for i, entry in enumerate(self.pylib_log, 1):
            lines += [f"{i}. {entry['title']}"]
            for k, v in entry.get("params", []):
                lines.append(f"      {k:<12} = {v}")
            for ln in entry.get("lines", []):
                lines.append(f"      {ln}")
            lines += [""]

        # ---- method of calculation (most recent Lin-KK) ----
        if self.lin_kk is not None:
            last_lk = next((e for e in reversed(self.pylib_log)
                            if e["title"].startswith("Lin-KK")), None)
            params = {}
            if last_lk:
                params = {k: v for k, v in last_lk.get("params", [])}
            lines += [""]
            lines += self._pylib_lin_kk_method_lines(self.lin_kk, params)
            lines += [""]

        # ---- equations reference ----
        lines += [""]
        lines += ["EQUATIONS (from the impedance.py documentation)",
                  "============================================="]
        lines += PYLIB_REFERENCE_TEXT.splitlines()[2:]  # skip title line

        return "\n".join(lines)

    def _render_pylib_report_figures(self):
        """Draw the Lin-KK Nyquist + residual figures in the report tab."""
        self.pylib_report_fig.clear()
        if self.lin_kk is None:
            ax = self.pylib_report_fig.add_subplot(111)
            ax.text(0.5, 0.5, "Run the Lin-KK test to see figures",
                    ha="center", va="center", transform=ax.transAxes)
            ax.axis("off")
        else:
            gs = self.pylib_report_fig.add_gridspec(2, 1, height_ratios=[1, 1])
            ax1 = self.pylib_report_fig.add_subplot(gs[0])
            plot_lin_kk(ax1, self.frequency, self.Z, self.lin_kk)
            ax2 = self.pylib_report_fig.add_subplot(gs[1])
            plot_lin_kk_residuals(ax2, self.frequency, self.lin_kk)
        self.pylib_report_fig.tight_layout()
        try:
            self.pylib_report_canvas.draw()
        except Exception:  # noqa: BLE001
            pass

    def refresh_pylib_report(self):
        """Refresh the in-tab PyLib report (text + figures)."""
        if "pylib_report_text" not in self.__dict__:
            return
        self.pylib_report_text.configure(state="normal")
        self.pylib_report_text.delete("1.0", "end")
        self.pylib_report_text.insert("end", self._assemble_pylib_report())
        self.pylib_report_text.configure(state="disabled")
        self._render_pylib_report_figures()

    def _build_pylib_report_sections(self):
        """Structured PyLib report sections for export (HTML/Word/PDF)."""
        sections = []

        # operations log
        op_lines = []
        if not self.pylib_log:
            op_lines = ["(no PyLib operations performed)"]
        else:
            for i, entry in enumerate(self.pylib_log, 1):
                op_lines.append(f"{i}. {entry['title']}")
                for k, v in entry.get("params", []):
                    op_lines.append(f"      {k:<12} = {v}")
                for ln in entry.get("lines", []):
                    op_lines.append(f"      {ln}")
        sections.append({"heading": "Operations performed", "lines": op_lines})

        # method of calculation
        if self.lin_kk is not None:
            last_lk = next((e for e in reversed(self.pylib_log)
                            if e["title"].startswith("Lin-KK")), None)
            params = {k: v for k, v in last_lk.get("params", [])} if last_lk else {}
            sections.append({"heading": "Lin-KK method of calculation",
                             "lines": self._pylib_lin_kk_method_lines(
                                 self.lin_kk, params)})
            sections.append({"heading": "Lin-KK results",
                             "lines": self.lin_kk.summary_lines()})
            sections.append({"heading": "Lin-KK fitted RC elements",
                             "table": {"header":
                                       ["k", "τ_k (s)", "R_k (Ω)"],
                                       "rows": self._pylib_tau_table(
                                           self.lin_kk)[1:]}})

        # figures
        if self.lin_kk is not None:
            fig1 = Figure(figsize=(6.5, 4.5), dpi=120)
            plot_lin_kk(fig1.add_subplot(111), self.frequency, self.Z,
                        self.lin_kk)
            fig2 = Figure(figsize=(6.5, 3.4), dpi=120)
            plot_lin_kk_residuals(fig2.add_subplot(111), self.frequency,
                                  self.lin_kk)
            sections.append({"heading": "Lin-KK figures",
                             "figures": [fig1, fig2]})

        # equations reference
        sections.append({"heading": "Equations (impedance.py documentation)",
                         "lines": PYLIB_REFERENCE_TEXT.splitlines()[2:]})

        return sections

    def export_pylib_report(self):
        """Export the PyLib report in the chosen format (+ Excel)."""
        if self.Z is None:
            messagebox.showinfo("PyLib report", "Load data first.")
            return
        fmt = self._choose_report_format()
        if not fmt:
            return
        exts = {"html": ".html", "docx": ".docx", "pdf": ".pdf"}
        ftypes = {"html": [("HTML", "*.html")],
                  "docx": [("Word document", "*.docx")],
                  "pdf": [("PDF", "*.pdf")]}
        path = filedialog.asksaveasfilename(
            defaultextension=exts[fmt], filetypes=ftypes[fmt],
            title="Save PyLib report")
        if not path:
            return

        sections = self._build_pylib_report_sections()
        title = "PyLib Report — Methods & Equations"

        try:
            if fmt == "html":
                write_html_report(path, title, sections)
            elif fmt == "docx":
                write_docx_report(path, title, sections)
            else:
                write_pdf_report(path, title, sections)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Export error", str(e))
            return

        # always write the Excel workbook alongside
        xlsx_path = os.path.splitext(path)[0] + ".xlsx"
        try:
            self._write_workbook(xlsx_path)
        except Exception as e:  # noqa: BLE001
            messagebox.showwarning(
                "Excel export", f"PyLib report written, but the Excel workbook "
                                f"could not be created:\n{e}")
            self.set_status(f"PyLib report written to {path}")
            return

        self.set_status(f"PyLib report written to {path} (+ {xlsx_path})")
        messagebox.showinfo(
            "Export", f"PyLib report written to:\n{path}\n\n"
                      f"Excel workbook written to:\n{xlsx_path}")

    # ------------------------------------------------------------------ #
    # data loading / generation                                           #
    # ------------------------------------------------------------------ #
    def _set_data(self, freq, Z, source):
        freq = np.asarray(freq, dtype=float)
        Z = np.asarray(Z, dtype=complex)
        self.raw_frequency = freq
        self.raw_Z = Z
        self.frequency = freq
        self.Z = Z
        self.data = source
        # new data -> reset preprocessing to the default (no change) mode
        self.preprocess_mode.set("default")
        self.pp_summary.set("no preprocessing")
        self.fit = None
        self.kk = None
        self.drt = None
        self.autofit = None
        self.lin_kk = None
        self.pylib_log = []
        self._reset_drt_extra()
        self._update_data_label()
        self.set_status(f"Loaded {len(freq)} points")
        self.refresh_report()
        self._schedule_plot()

    def _reset_drt_extra(self):
        """Clear the DRT sub-results (peaks / BHT / credible band)."""
        self.drt_peaks = None
        self.drt_bht = None
        self.drt_credible = None

    def _update_data_label(self):
        n = len(self.frequency) if self.frequency is not None else 0
        nraw = len(self.raw_frequency) if self.raw_frequency is not None else 0
        if self.frequency is not None and n:
            line1 = f"{self.data if isinstance(self.data, str) else 'data'}"
            line2 = f"{n} points,  {self.frequency.min():.4g} – " \
                    f"{self.frequency.max():.4g} Hz"
            if n != nraw:
                line2 += f"  (raw: {nraw} pts)"
            self.lbl_data.config(text=f"{line1}\n{line2}")

    def apply_preprocessing(self):
        """Apply the selected preprocessing mode to the *raw* data."""
        if self.raw_Z is None:
            messagebox.showinfo("Preprocessing", "Load data first.")
            return
        mode = self.preprocess_mode.get()
        sigma = self.pp_sigma.get()
        f, Z, n, msg = clean_spectrum(self.raw_frequency, self.raw_Z,
                                      mode=mode, sigma=sigma)
        self.frequency = f
        self.Z = Z
        self.pp_summary.set(msg)
        # results computed on the old data are no longer valid
        self.fit = None
        self.kk = None
        self.drt = None
        self.autofit = None
        self._reset_drt_extra()
        self._update_data_label()
        self._note = f"Preprocessing: {msg}"
        self.refresh_report()
        self._schedule_plot()
        self.set_status(f"Preprocessing applied: {msg}")

    def _set_demo(self, name):
        demos = demo_datasets()
        freq, Z = demos[name]
        self._set_data(freq, Z, f"Demo: {name}")
        s = DEMO_DATASETS[name]
        self.circuit_text.set(s["circuit"])
        self.parse_circuit_cmd()
        # seed the parameters with the true values for a good start
        self.param_table.update_values_from(s["params"])
        self._note = f"Loaded demo dataset: {name}"
        self.refresh_report()

    def load_file(self):
        path = filedialog.askopenfilename(
            title="Load impedance data",
            filetypes=[("Data files", "*.txt *.csv *.dat *.tsv *.z"),
                       ("All files", "*.*")])
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
            data = parse_impedance_text(text)
        except ValueError as e:
            # auto-detect failed -> offer manual column assignment
            if messagebox.askyesno(
                    "Column detection",
                    f"Automatic column detection failed:\n{e}\n\n"
                    "Open the manual column-assignment dialog?"):
                data = self._manual_load(path, text)
            else:
                return
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Load error", str(e))
            return
        self._set_data(data.frequency, data.Z, os.path.basename(path))
        self.fit = None
        self.kk = None
        self.drt = None
        self.autofit = None
        self._reset_drt_extra()
        self._note = f"Loaded {os.path.basename(path)}"
        self.refresh_report()

    def _manual_load(self, path, text):
        # simple header/column dialog
        lines = [ln for ln in text.splitlines()
                 if ln.strip() and not ln.lstrip().startswith(("#", ";"))]
        # detect delimiter
        delim = None
        for ch in (",", "\t", ";"):
            if lines and ch in lines[0]:
                delim = ch
                break

        def split_line(s):
            return [p.strip() for p in s.split(delim)] if delim else s.split()

        first = split_line(lines[0]) if lines else []
        header = first if first and not all(_is_number(t) for t in first) else []
        if not header:
            ncol = len(split_line(lines[1])) if len(lines) > 1 else len(first)
            header = [f"col{i}" for i in range(ncol)]

        dlg = tk.Toplevel(self)
        dlg.title("Assign columns")
        dlg.transient(self)
        dlg.grab_set()
        tk.Label(dlg, text="Select which column holds each quantity:").grid(
            row=0, column=0, columnspan=2, pady=6)

        choices = ["(none)"] + [f"{i}: {h}" for i, h in enumerate(header)]
        vars_ = {}
        labels = ["Frequency", "Z' (real)", "Z'' (imaginary)",
                  "|Z| (modulus)", "Phase"]
        for r, lab in enumerate(labels, start=1):
            tk.Label(dlg, text=lab).grid(row=r, column=0, sticky="w", padx=6)
            v = tk.StringVar(value=choices[0])
            c = ttk.Combobox(dlg, textvariable=v, values=choices, width=22,
                             state="readonly")
            c.grid(row=r, column=1, padx=6, pady=2)
            vars_[lab] = v
        phase_mode = tk.StringVar(value="degrees")
        ttk.Radiobutton(dlg, text="degrees", variable=phase_mode,
                        value="degrees").grid(row=6, column=1, sticky="w")
        ttk.Radiobutton(dlg, text="radians", variable=phase_mode,
                        value="radians").grid(row=7, column=1, sticky="w")
        tk.Label(dlg, text="Phase units:").grid(row=6, column=0, sticky="w",
                                                padx=6)

        result = {}

        def ok():
            idx = {}
            for lab, v in vars_.items():
                s = v.get()
                if s != "(none)":
                    idx[lab] = int(s.split(":")[0])
            if "Frequency" not in idx:
                messagebox.showwarning("Columns", "Frequency column required.",
                                       parent=dlg)
                return
            cmap = {"freq": idx["Frequency"]}
            if "Z' (real)" in idx and "Z'' (imaginary)" in idx:
                cmap["real"] = idx["Z' (real)"]
                cmap["imag"] = idx["Z'' (imaginary)"]
            elif "|Z| (modulus)" in idx and "Phase" in idx:
                cmap["mod"] = idx["|Z| (modulus)"]
                cmap["phase"] = idx["Phase"]
                cmap["phase_deg"] = (phase_mode.get() == "degrees")
            else:
                messagebox.showwarning(
                    "Columns", "Provide either Z'-Z'' or |Z|-phase.", parent=dlg)
                return
            result["map"] = cmap
            dlg.destroy()

        ttk.Button(dlg, text="OK", command=ok).grid(row=8, column=0, pady=8)
        ttk.Button(dlg, text="Cancel", command=dlg.destroy).grid(
            row=8, column=1, pady=8)
        self.wait_window(dlg)
        if "map" not in result:
            return None
        return parse_impedance_text(text, column_map=result["map"])

    def paste_data(self):
        dlg = tk.Toplevel(self)
        dlg.title("Paste impedance data")
        dlg.transient(self)
        dlg.geometry("520x360")
        tk.Label(dlg, text="Paste freq + Z' + Z'' (or |Z| + phase) below:"
                 ).pack(anchor="w", padx=8, pady=4)
        txt = tk.Text(dlg, wrap="none")
        txt.pack(fill="both", expand=True, padx=8)
        txt.insert("1.0", "freq_Hz\tZre\tZim\n"
                          "1e5\t120\t-30\n1e4\t150\t-80\n1e3\t200\t-100\n")
        out = {}

        def ok():
            s = txt.get("1.0", "end")
            try:
                out["data"] = parse_impedance_text(s)
            except Exception as e:  # noqa: BLE001
                messagebox.showerror("Parse error", str(e), parent=dlg)
                return
            dlg.destroy()

        ttk.Button(dlg, text="Load", command=ok).pack(side="left", padx=8,
                                                      pady=6)
        ttk.Button(dlg, text="Cancel", command=dlg.destroy).pack(side="left")
        self.wait_window(dlg)
        if "data" in out:
            self._set_data(out["data"].frequency, out["data"].Z, "Pasted data")
            self.fit = None
            self.kk = None
            self.drt = None
            self.autofit = None
            self._reset_drt_extra()
            self._note = "Pasted data loaded"
            self.refresh_report()

    def save_file(self):
        if self.Z is None:
            messagebox.showinfo("Save", "No data loaded.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv"), ("Text", "*.txt")])
        if not path:
            return
        from eis.data import ImpedanceData
        d = ImpedanceData(frequency=self.frequency, Z=self.Z, source="data")
        save_impedance(d, path)
        self.set_status(f"Saved {path}")

    def simulate_dialog(self):
        dlg = tk.Toplevel(self)
        dlg.title("Simulate data")
        dlg.transient(self)
        dlg.grab_set()
        f = ttk.Frame(dlg, padding=10)
        f.pack()
        fields = [
            ("Circuit", self.circuit_text.get()),
            ("f_min (Hz)", "1e-3"),
            ("f_max (Hz)", "1e5"),
            ("Points / decade", "10"),
            ("Noise (%)", "0.5"),
        ]
        vars_ = []
        for i, (lab, default) in enumerate(fields):
            ttk.Label(f, text=lab).grid(row=i, column=0, sticky="w", pady=2)
            v = tk.StringVar(value=default)
            ttk.Entry(f, textvariable=v, width=28).grid(row=i, column=1,
                                                        padx=6)
            vars_.append(v)
        ttk.Label(f, text="Parameters use the current table values.",
                  foreground="#666").grid(row=len(fields), column=0,
                                          columnspan=2, pady=4)
        out = {}

        def ok():
            try:
                ctext = vars_[0].get().strip()
                fmin = float(vars_[1].get())
                fmax = float(vars_[2].get())
                ppd = int(vars_[3].get())
                noise = float(vars_[4].get())
                if fmin <= 0 or fmax <= fmin:
                    raise ValueError("Invalid frequency range.")
                Circuit(ctext)  # validate
                params = self.param_table.values()
                out["args"] = (ctext, params, fmin, fmax, ppd, noise)
            except Exception as e:  # noqa: BLE001
                messagebox.showerror("Error", str(e), parent=dlg)
                return
            dlg.destroy()

        ttk.Button(f, text="Generate", command=ok).grid(
            row=len(fields) + 1, column=0, pady=8)
        ttk.Button(f, text="Cancel", command=dlg.destroy).grid(
            row=len(fields) + 1, column=1)
        self.wait_window(dlg)
        if "args" in out:
            ctext, params, fmin, fmax, ppd, noise = out["args"]
            freq, Z = simulate(ctext, params, freq_min=fmin, freq_max=fmax,
                               points_per_decade=ppd, noise_pct=noise)
            self._set_data(freq, Z, f"Simulated: {ctext}")
            self.circuit_text.set(ctext)
            self.parse_circuit_cmd()
            self._note = f"Simulated {ctext}  (noise {noise}%, {len(freq)} pts)"
            self.refresh_report()

    # ------------------------------------------------------------------ #
    # circuit handling                                                    #
    # ------------------------------------------------------------------ #
    def _insert_element(self, sym):
        cur = self.entry_circuit
        pos = cur.index("insert")
        cur.insert(pos, sym)
        cur.focus_set()

    def parse_circuit_cmd(self):
        text = self.circuit_text.get().strip()
        try:
            self.circuit = Circuit(text)
        except CircuitError as e:
            messagebox.showerror("Circuit error", str(e))
            return
        keep = self.param_table.values()
        self.param_table.set_circuit(self.circuit, keep_values=keep)
        self.set_status(f"Parsed circuit: {text} "
                        f"({self.circuit.n_params} parameters)")
        self.refresh_report()
        self._schedule_plot()

    def auto_guess(self):
        if self.Z is None:
            messagebox.showinfo("Guess", "Load data first.")
            return
        if self.circuit is None:
            self.parse_circuit_cmd()
        if self.circuit is None:
            return
        guess = self._initial_guess(self.circuit, self.frequency, self.Z)
        self.param_table.update_values_from(guess)
        self.set_status("Initial values guessed from the data")

    def _initial_guess(self, circuit, freq, Z):
        """Heuristic initial values from the data shape."""
        omega = 2 * np.pi * freq
        Z = np.asarray(Z)
        # high-frequency real limit
        r0 = float(Z.real[np.argmax(freq)])
        r_total = float(Z.real[np.argmin(freq)]) - r0
        r_total = max(r_total, 1e-6)

        # peak frequency of -Z'' for capacitance estimate
        neg_im = -Z.imag
        i_peak = int(np.argmax(neg_im))
        f_peak = freq[i_peak]

        meta = circuit.metadata()
        guess = {}

        # collect resistors
        r_series = [m for m in meta if m["symbol"] == "R"]

        # assign R0 = the first R (assumed series, high-freq)
        for i, m in enumerate(r_series):
            if i == 0:
                guess[m["name"]] = r0
            else:
                guess[m["name"]] = r_total / max(len(r_series) - 1, 1)

        # capacitances / CPE / Warburg / Gerischer
        r_arc = r_total
        for m in meta:
            sym = m["symbol"]
            if sym == "C":
                guess[m["name"]] = 1.0 / (omega[i_peak] * r_arc)
            elif sym == "Q":
                guess[m["name"]] = 1.0 / (omega[i_peak] * r_arc)
            elif sym == "L":
                guess[m["name"]] = 1e-6
            elif sym in ("W", "Wo", "Ws"):
                guess[m["name"]] = r_total
            elif sym == "G":
                guess[m["name"]] = 1.0 / r_total

        # secondary parameters (CPE exponent, Warburg τ, Gerischer K)
        for m in meta:
            if m["template"] == "n":
                guess.setdefault(m["name"], 0.8)
            elif m["template"] in ("tau_o", "tau_s"):
                guess.setdefault(m["name"], 1.0 / omega[i_peak])
            elif m["template"] == "K":
                guess.setdefault(m["name"], omega[i_peak])
        return guess

    # ------------------------------------------------------------------ #
    # circuit library                                                     #
    # ------------------------------------------------------------------ #
    def open_library(self):
        dlg = tk.Toplevel(self)
        dlg.title("Circuit library")
        dlg.geometry("880x600")
        dlg.transient(self)
        self._lib_dialog = dlg

        left = ttk.Frame(dlg, padding=(8, 8))
        left.pack(side="left", fill="y")
        self.lib_tree = ttk.Treeview(left, show="tree", selectmode="browse")
        self.lib_tree.pack(side="left", fill="both", expand=True)
        lsb = ttk.Scrollbar(left, orient="vertical",
                            command=self.lib_tree.yview)
        lsb.pack(side="right", fill="y")
        self.lib_tree.configure(yscrollcommand=lsb.set)

        from collections import defaultdict
        bycat = defaultdict(list)
        for e in CIRCUIT_LIBRARY:
            bycat[e["cat"]].append(e)
        self.lib_entries = {}
        for cat in LIBRARY_CATEGORIES:
            if cat not in bycat:
                continue
            cat_id = self.lib_tree.insert("", "end", text=cat, open=True)
            for e in bycat[cat]:
                item = self.lib_tree.insert(cat_id, "end", text=e["name"])
                self.lib_entries[item] = e

        right = ttk.Frame(dlg, padding=(8, 8))
        right.pack(side="left", fill="both", expand=True)
        self.lib_fig = Figure(figsize=(6.2, 3.4), dpi=100)
        self.lib_canvas = FigureCanvasTkAgg(self.lib_fig, master=right)
        self.lib_canvas.get_tk_widget().pack(fill="both", expand=True)
        self.lib_info = tk.Text(right, height=8, wrap="word",
                                font=("Courier", 9), state="disabled")
        self.lib_info.pack(fill="x", pady=(6, 0))

        btns = ttk.Frame(right)
        btns.pack(fill="x", pady=(6, 0))
        ttk.Button(btns, text="Use this circuit",
                   command=self._lib_apply).pack(side="left")
        ttk.Button(btns, text="Close",
                   command=dlg.destroy).pack(side="right")

        self.lib_tree.bind("<<TreeviewSelect>>", self._lib_select)
        first = next(iter(self.lib_entries), None)
        if first:
            self.lib_tree.selection_set(first)
            self._lib_select()

    def _lib_select(self, event=None):
        sel = self.lib_tree.selection()
        if not sel:
            return
        e = self.lib_entries.get(sel[0])
        if not e:
            return
        self._lib_entry = e
        tree = parse_circuit(e["circuit"])
        self.lib_fig.clear()
        ax = self.lib_fig.add_subplot(111)
        draw_schematic(ax, tree, values=e.get("params"), title=e["name"])
        self.lib_fig.tight_layout()
        self.lib_canvas.draw()

        lines = [f"Name     : {e['name']}",
                 f"Category : {e['cat']}",
                 f"Circuit  : {e['circuit']}"]
        if e.get("note"):
            lines.append(f"Note     : {e['note']}")
        if e.get("params"):
            lines += ["", "Default parameters:"]
            c = Circuit(e["circuit"])
            for m in c.metadata():
                if m["name"] in e["params"]:
                    lines.append(f"  {m['name']:<6} = "
                                 f"{e['params'][m['name']]:.4g}  {m['units']}")
        self.lib_info.configure(state="normal")
        self.lib_info.delete("1.0", "end")
        self.lib_info.insert("end", "\n".join(lines))
        self.lib_info.configure(state="disabled")

    def _lib_apply(self):
        e = getattr(self, "_lib_entry", None)
        if not e:
            return
        self.circuit_text.set(e["circuit"])
        self.parse_circuit_cmd()
        if e.get("params"):
            self.param_table.update_values_from(e["params"])
            self.refresh_report()
        self.set_status(f"Applied circuit: {e['name']}")
        if hasattr(self, "_lib_dialog"):
            try:
                self._lib_dialog.destroy()
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------ #
    # graphical circuit editor                                            #
    # ------------------------------------------------------------------ #
    def _groups_from_circuit(self, text):
        """Flatten a circuit string into a list of series-connected groups,
        each group being a list of parallel element expressions.  Nested
        sub-circuits are preserved as opaque parenthesised strings."""
        text = text.strip()
        if not text:
            return []
        try:
            tree = parse_circuit(text)
        except CircuitError:
            return [[text]]
        groups = []

        def collect_parallel(node):
            elems = []
            if node[0] == "elem":
                elems.append(f"{node[1]}{node[2]}")
            elif node[0] == "parallel":
                for c in node[1]:
                    if c[0] == "elem":
                        elems.append(f"{c[1]}{c[2]}")
                    elif c[0] == "series":
                        elems.append("(" + _tree_to_string(c) + ")")
                    else:
                        elems.append(_tree_to_string(c))
            else:
                elems.append("(" + _tree_to_string(node) + ")")
            return elems

        def walk(node):
            if node[0] == "series":
                for c in node[1]:
                    walk(c)
            elif node[0] == "parallel":
                groups.append(collect_parallel(node))
            else:
                groups.append(collect_parallel(node))

        walk(tree)
        return groups

    def _groups_to_string(self, groups):
        parts = []
        for g in groups:
            if len(g) == 1:
                parts.append(g[0])
            else:
                parts.append("(" + "/".join(g) + ")")
        return "-".join(parts)

    def open_editor(self):
        dlg = tk.Toplevel(self)
        dlg.title("Graphical circuit editor")
        dlg.geometry("900x620")
        dlg.transient(self)
        self._ed_dialog = dlg
        self.ed_groups = self._groups_from_circuit(self.circuit_text.get())

        top = ttk.Frame(dlg, padding=(8, 6))
        top.pack(fill="x")
        self.ed_mode = tk.StringVar(value="series")
        ttk.Radiobutton(top, text="Add in series", variable=self.ed_mode,
                        value="series").pack(side="left")
        ttk.Radiobutton(top, text="Add in parallel (to selection)",
                        variable=self.ed_mode,
                        value="parallel").pack(side="left")
        ttk.Separator(top, orient="vertical").pack(side="left", fill="y",
                                                   padx=8)
        ttk.Label(top, text="Element:").pack(side="left")
        for sym in ELEMENT_ORDER:
            ttk.Button(top, text=sym, width=3,
                       command=lambda s=sym: self._ed_add(s)
                       ).pack(side="left", padx=1)

        mid = ttk.Frame(dlg, padding=(8, 0))
        mid.pack(fill="both", expand=True)
        lst = ttk.Frame(mid, padding=(0, 0, 8, 0))
        lst.pack(side="left", fill="y")
        ttk.Label(lst, text="Series chain (groups):").pack(anchor="w")
        self.ed_list = tk.Listbox(lst, width=26, height=20,
                                  exportselection=False)
        self.ed_list.pack(fill="both", expand=True, pady=(2, 0))
        self.ed_list.bind("<<ListboxSelect>>",
                          lambda e: self._ed_refresh())
        ttk.Label(lst, text="Each row is one group;\nmultiple elements "
                            "in a group are in parallel.",
                  foreground="#666", wraplength=180, justify="left").pack(
            anchor="w", pady=(4, 0))

        self.ed_fig = Figure(figsize=(5.6, 4.4), dpi=100)
        self.ed_canvas = FigureCanvasTkAgg(self.ed_fig, master=mid)
        self.ed_canvas.get_tk_widget().pack(side="left", fill="both",
                                            expand=True)

        bottom = ttk.Frame(dlg, padding=(8, 6))
        bottom.pack(fill="x")
        self.ed_circuit_var = tk.StringVar()
        ttk.Label(bottom, text="Circuit:").pack(side="left")
        ttk.Entry(bottom, textvariable=self.ed_circuit_var,
                  width=46).pack(side="left", padx=4)
        ttk.Button(bottom, text="Delete selected group",
                   command=self._ed_delete).pack(side="left", padx=2)
        ttk.Button(bottom, text="Clear", command=self._ed_clear).pack(
            side="left", padx=2)
        ttk.Button(bottom, text="Apply to app",
                   command=self._ed_apply).pack(side="right", padx=2)
        ttk.Button(bottom, text="Cancel",
                   command=dlg.destroy).pack(side="right")

        self._ed_refresh()

    def _ed_refresh(self, event=None):
        self.ed_list.delete(0, "end")
        for g in self.ed_groups:
            label = "/".join(g) if len(g) > 1 else g[0]
            self.ed_list.insert("end", label)
        if self.ed_list.size() and not self.ed_list.curselection():
            self.ed_list.selection_set(0)
        circ = self._groups_to_string(self.ed_groups)
        self.ed_circuit_var.set(circ)

        self.ed_fig.clear()
        ax = self.ed_fig.add_subplot(111)
        if self.ed_groups:
            try:
                tree = parse_circuit(circ)
                draw_schematic(ax, tree, title=circ)
            except CircuitError:
                ax.text(0.5, 0.5, "(invalid circuit)", ha="center",
                        va="center", transform=ax.transAxes)
                ax.axis("off")
        else:
            ax.text(0.5, 0.5, "Add elements to build a circuit",
                    ha="center", va="center", transform=ax.transAxes)
            ax.axis("off")
        self.ed_fig.tight_layout()
        self.ed_canvas.draw()

    def _ed_add(self, sym):
        counts = {}
        for g in self.ed_groups:
            for e in g:
                m = re.match(r"([A-Za-z]+)(\d+)$", e)
                if m:
                    s = m.group(1)
                    counts[s] = max(counts.get(s, -1), int(m.group(2)))
        idx = counts.get(sym, -1) + 1
        expr = f"{sym}{idx}"
        if self.ed_mode.get() == "parallel" and self.ed_groups:
            sel = self.ed_list.curselection()
            gidx = int(sel[0]) if sel else len(self.ed_groups) - 1
            self.ed_groups[gidx].append(expr)
        else:
            self.ed_groups.append([expr])
        self._ed_refresh()

    def _ed_delete(self):
        sel = self.ed_list.curselection()
        if not sel:
            return
        gidx = int(sel[0])
        self.ed_groups.pop(gidx)
        self._ed_refresh()

    def _ed_clear(self):
        self.ed_groups = []
        self._ed_refresh()

    def _ed_apply(self):
        circ = self._groups_to_string(self.ed_groups)
        if not circ:
            messagebox.showinfo("Editor", "Circuit is empty.")
            return
        try:
            Circuit(circ)
        except CircuitError as e:
            messagebox.showerror("Editor", str(e))
            return
        self.circuit_text.set(circ)
        self.parse_circuit_cmd()
        self.set_status(f"Applied circuit from editor: {circ}")
        try:
            self._ed_dialog.destroy()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ #
    # automatic model selection                                           #
    # ------------------------------------------------------------------ #
    def open_autofit(self):
        if self.Z is None:
            messagebox.showinfo("Auto-fit", "Load data first.")
            return
        dlg = tk.Toplevel(self)
        dlg.title("Automatic model selection")
        dlg.geometry("880x580")
        dlg.transient(self)
        self._af_dialog = dlg

        opts = ttk.Frame(dlg, padding=(8, 6))
        opts.pack(fill="x")
        ttk.Label(opts, text="Restarts:").grid(row=0, column=0, sticky="w")
        self.af_restarts = tk.IntVar(value=2)
        ttk.Spinbox(opts, from_=1, to=8, textvariable=self.af_restarts,
                    width=4).grid(row=0, column=1, sticky="w")
        ttk.Label(opts, text="Refine top:").grid(row=0, column=2, sticky="w",
                                                 padx=(12, 0))
        self.af_refit = tk.IntVar(value=0)
        ttk.Spinbox(opts, from_=0, to=16, textvariable=self.af_refit,
                    width=4).grid(row=0, column=3, sticky="w")
        ttk.Label(opts, text="Max models (0=all):").grid(
            row=0, column=4, sticky="w", padx=(12, 0))
        self.af_max = tk.IntVar(value=0)
        ttk.Spinbox(opts, from_=0, to=100, textvariable=self.af_max,
                    width=5).grid(row=0, column=5, sticky="w")
        ttk.Label(opts, text="Weight:").grid(row=0, column=6, sticky="w",
                                             padx=(12, 0))
        self.af_weight = tk.StringVar(value=self.weight_mode.get())
        ttk.Combobox(opts, textvariable=self.af_weight,
                     values=list(WEIGHT_MODES), width=9,
                     state="readonly").grid(row=0, column=7)

        pframe = ttk.Frame(dlg, padding=(8, 4))
        pframe.pack(fill="x")
        self.af_progress = ttk.Progressbar(pframe, mode="determinate")
        self.af_progress.pack(fill="x")
        self.af_status = ttk.Label(pframe, text="Ready")
        self.af_status.pack(anchor="w")

        rframe = ttk.Frame(dlg, padding=(8, 4))
        rframe.pack(fill="both", expand=True)

        # ranked table (left) + match-details section (right)
        table = ttk.Frame(rframe)
        table.pack(side="left", fill="both", expand=True)
        cols = ("rank", "name", "circuit", "match", "rms", "aic",
                "redchi2", "sumerr", "note")
        self.af_tree = ttk.Treeview(table, columns=cols, show="headings",
                                    selectmode="browse")
        for c, txt, w, a in (("rank", "#", 34, "e"), ("name", "Model", 190, "w"),
                             ("circuit", "Circuit", 120, "w"),
                             ("match", "Match %", 70, "e"),
                             ("rms", "RMS %", 66, "e"),
                             ("aic", "AIC", 82, "e"),
                             ("redchi2", "red χ²", 72, "e"),
                             ("sumerr", "Σ err %", 70, "e"),
                             ("note", "Note", 90, "w")):
            self.af_tree.heading(c, text=txt)
            self.af_tree.column(c, width=w, anchor=a)
        vsb = ttk.Scrollbar(table, orient="vertical",
                            command=self.af_tree.yview)
        self.af_tree.configure(yscrollcommand=vsb.set)
        self.af_tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        self.af_tree.tag_configure("green", background="#c8f0c8")
        self.af_tree.tag_configure("yellow", background="#fff3b0")
        self.af_tree.tag_configure("red", background="#ffc4c4")
        self.af_tree.bind("<<TreeviewSelect>>", self._af_on_select)

        # ---- match-details section (next to the table) ----------------- #
        side = ttk.LabelFrame(rframe, text="Match details", padding=(6, 4))
        side.pack(side="right", fill="y", padx=(8, 0))
        self.af_match_lbl = ttk.Label(side, text="—", font=("Helvetica", 12,
                                                            "bold"),
                                      anchor="center", width=20)
        self.af_match_lbl.pack(fill="x", pady=(0, 4))
        self.af_detail = tk.Text(side, wrap="word", font=("Courier", 9),
                                 width=34, height=22, state="disabled")
        self.af_detail.pack(fill="both", expand=True)
        legend = ttk.Frame(side)
        legend.pack(fill="x", pady=(6, 0))
        ttk.Label(legend, text="■", foreground="#2ca02c").pack(side="left")
        ttk.Label(legend, text="best (≥80%)", foreground="#333"
                  ).pack(side="left", padx=(0, 8))
        ttk.Label(legend, text="■", foreground="#f4c430").pack(side="left")
        ttk.Label(legend, text="medium", foreground="#333"
                  ).pack(side="left", padx=(0, 8))
        ttk.Label(legend, text="■", foreground="#d62728").pack(side="left")
        ttk.Label(legend, text="poor (<40%)", foreground="#333"
                  ).pack(side="left")

        btns = ttk.Frame(dlg, padding=(8, 6))
        btns.pack(fill="x")
        ttk.Button(btns, text="Run", command=self._autofit_run).pack(
            side="left")
        ttk.Button(btns, text="Use best",
                   command=self._autofit_use_best).pack(side="left", padx=4)
        ttk.Button(btns, text="Use selected",
                   command=self._autofit_use_selected).pack(side="left",
                                                            padx=4)
        ttk.Button(btns, text="Close", command=dlg.destroy).pack(side="right")

        self._af_results = None

    def _autofit_run(self):
        if self._busy:
            messagebox.showinfo("Busy", "A computation is already running.")
            return
        freq, Z = self.frequency, self.Z
        n_restarts = int(self.af_restarts.get())
        refit_top = int(self.af_refit.get())
        max_models = int(self.af_max.get()) or None
        weights = self.af_weight.get()
        total_models = len(CIRCUIT_LIBRARY)
        if max_models is not None:
            total_models = min(max_models, total_models)
        self.af_progress.configure(maximum=total_models, value=0)
        self._busy = True
        self.set_status("Automatic model selection…")
        self._worker_result = {}
        self._worker_error = {}

        def progress(done, total, name):
            # marshal to the Tk main thread (guarded — Tkinter is not
            # strictly thread-safe)
            try:
                self.after(0, self._af_update_progress, done, total, name)
            except Exception:  # noqa: BLE001
                pass

        def worker():
            try:
                self._worker_result["res"] = auto_fit(
                    freq, Z, weights=weights, n_restarts=n_restarts,
                    refit_top=refit_top, max_models=max_models,
                    progress=progress)
            except Exception as e:  # noqa: BLE001
                self._worker_error["err"] = e

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        self.after(80, self._poll_af, t)

    def _af_update_progress(self, done, total, name):
        self.af_progress.configure(value=done)
        self.af_status.config(text=f"Fitting {done}/{total}: {name}")

    def _poll_af(self, t):
        if t.is_alive():
            self.after(80, self._poll_af, t)
            return
        self._busy = False
        if "err" in self._worker_error:
            messagebox.showerror("Auto-fit error",
                                 str(self._worker_error["err"]))
            self.set_status("Auto-fit failed")
            return
        res = self._worker_result["res"]
        self._af_results = res
        self.autofit = res
        self.af_tree.delete(*self.af_tree.get_children())
        for m in res.models:
            sum_err = "" if not np.isfinite(m.param_err_sum) else \
                f"{m.param_err_sum:.3g}"
            self.af_tree.insert(
                "", "end",
                values=(m.rank, m.name, m.circuit, f"{m.match_pct:.1f}",
                        f"{m.rms:.3f}", f"{m.aic:.4g}",
                        f"{m.red_chi2:.4g}", sum_err, m.note),
                tags=(m.grade,))
        self.set_status(f"Auto-fit complete — best model: {res.best.name}")
        self.refresh_report()

    def _af_on_select(self, event):
        """Populate the match-details section for the selected model."""
        res = getattr(self, "_af_results", None) or self.autofit
        if not res:
            return
        sel = self.af_tree.selection()
        if not sel:
            return
        rank = int(self.af_tree.item(sel[0])["values"][0])
        ms = next((m for m in res.models if m.rank == rank), None)
        if ms is None:
            return
        # colour + percentage banner
        self.af_match_lbl.configure(text=f"{ms.match_pct:.1f} %  ({ms.grade})")
        color = {"green": "#2ca02c", "yellow": "#d9a406",
                 "red": "#d62728"}[ms.grade]
        self.af_match_lbl.configure(foreground=color)
        # detail text: per-element errors + sums
        lines = [ms.name, f"circuit: {ms.circuit}", "",
                 f"match      : {ms.match_pct:.1f} %",
                 f"RMS resid. : {ms.rms:.3f} %",
                 f"AIC        : {ms.aic:.4g}",
                 f"red χ²     : {ms.red_chi2:.4g}", ""]
        if ms.fit is not None:
            lines.append("Element errors (%):")
            for nm, v, rel in zip(ms.fit.parameter_names, ms.fit.values,
                                  ms.fit.relative_errors):
                rel_s = "—" if not np.isfinite(rel) else f"{rel:.2f}"
                flag = " (fixed)" if ms.fit.fixed[
                    ms.fit.parameter_names.index(nm)] else ""
                lines.append(f"  {nm:<7} = {v:.4g}   ±{rel_s}%{flag}")
            mean_rel, sum_rel, max_rel = (ms.param_err_mean,
                                          ms.param_err_sum,
                                          ms.param_err_max)
            lines += ["",
                      f"Σ element errors : {ms._fmt(sum_rel)} %",
                      f"mean element err : {ms._fmt(mean_rel)} %",
                      f"max element err  : {ms._fmt(max_rel)} %"]
        if ms.note:
            lines += ["", f"note: {ms.note}"]
        self.af_detail.configure(state="normal")
        self.af_detail.delete("1.0", "end")
        self.af_detail.insert("end", "\n".join(lines))
        self.af_detail.configure(state="disabled")

    def _autofit_use_best(self):
        res = getattr(self, "_af_results", None) or self.autofit
        if not res:
            messagebox.showinfo("Auto-fit", "Run the auto-fit first.")
            return
        self._apply_model_score(res.best)

    def _autofit_use_selected(self):
        res = getattr(self, "_af_results", None) or self.autofit
        if not res:
            messagebox.showinfo("Auto-fit", "Run the auto-fit first.")
            return
        sel = self.af_tree.selection()
        if not sel:
            messagebox.showinfo("Auto-fit", "Select a model first.")
            return
        rank = int(self.af_tree.item(sel[0])["values"][0])
        ms = next(m for m in res.models if m.rank == rank)
        self._apply_model_score(ms)

    def _apply_model_score(self, ms):
        self.circuit_text.set(ms.circuit)
        self.parse_circuit_cmd()
        if ms.fit is not None:
            self.fit = ms.fit
            self.param_table.update_values_from(
                dict(zip(ms.fit.parameter_names, ms.fit.values)))
            self.refresh_report()
            self._schedule_plot()
        self.set_status(f"Applied model: {ms.name}")
        if hasattr(self, "_af_dialog"):
            try:
                self._af_dialog.destroy()
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------ #
    # fitting                                                             #
    # ------------------------------------------------------------------ #
    def run_fit(self):
        if self.Z is None:
            messagebox.showinfo("Fit", "Load data first.")
            return
        if self.circuit is None:
            self.parse_circuit_cmd()
        if self.circuit is None:
            return

        text = self.circuit.text
        initial = self.param_table.values()
        fixed = self.param_table.fixed_names()
        bounds = self.param_table.bounds()
        weights = self.weight_mode.get()
        freq, Z = self.frequency, self.Z

        # quick sanity: enough points vs parameters
        n_free = self.circuit.n_params - len(fixed)
        if 2 * len(freq) <= n_free:
            messagebox.showerror(
                "Fit", f"Too few data points ({len(freq)}) for "
                       f"{n_free} free parameters.")
            return

        self._run_async(
            lambda: fit_circuit(text, freq, Z, initial=initial,
                                bounds=bounds, fixed=fixed, weights=weights),
            on_done=self._fit_done, busy_label="Fitting…")

    def _fit_done(self, res):
        self.fit = res
        if res.success:
            self.set_status(f"Fit converged in {res.nfev} evaluations "
                            f"(red χ² = {res.red_chi2:.3g})")
        else:
            self.set_status(f"Fit did not fully converge: {res.message}")
        # update table with fitted values
        self.param_table.update_values_from(dict(zip(res.parameter_names,
                                                     res.values)))
        self.refresh_report()
        self._schedule_plot()

    def clear_fit(self):
        self.fit = None
        self.autofit = None
        self.refresh_report()
        self._schedule_plot()
        self.set_status("Fit cleared")

    # ------------------------------------------------------------------ #
    # analysis                                                            #
    # ------------------------------------------------------------------ #
    def run_kk(self):
        if self.Z is None:
            messagebox.showinfo("KK", "Load data first.")
            return
        freq, Z = self.frequency, self.Z
        self._run_async(lambda: kramers_kronig_test(freq, Z),
                        on_done=self._kk_done, busy_label="KK test…")

    def _kk_done(self, res):
        self.kk = res
        self.set_status("KK test: " + ("compliant" if res.passed
                                       else "NOT compliant"))
        self.plot_type.set("Kramers-Kronig")
        self.refresh_report()
        self._schedule_plot()

    def run_drt(self):
        if self.Z is None:
            messagebox.showinfo("DRT", "Load data first.")
            return
        freq, Z = self.frequency, self.Z
        lam = slider_to_lambda(self.drt_lam.get())
        order = int(self.drt_order.get())
        nonneg = bool(self.drt_nonneg.get())
        self._run_async(
            lambda: compute_drt(freq, Z, lam=lam, derivative_order=order,
                                nonneg=nonneg),
            on_done=self._drt_done, busy_label="Computing DRT…")

    def _drt_done(self, res):
        self.drt = res
        self._reset_drt_extra()
        self.set_status(f"DRT computed (λ = {res.lam:.3g})")
        self.plot_type.set("DRT")
        self.refresh_report()
        self.refresh_drt_report()
        self._schedule_plot()

    # ------------------------------------------------------------------ #
    # plotting                                                            #
    # ------------------------------------------------------------------ #
    def _schedule_plot(self):
        # debounce: schedule a redraw shortly
        if hasattr(self, "_plot_after"):
            self.after_cancel(self._plot_after)
        self._plot_after = self.after(60, self.redraw)

    def redraw(self):
        pt = self.plot_type.get()
        if self.Z is None and pt != "Schematic":
            return
        self.figure.clear()

        if pt == "Nyquist":
            ax = self.figure.add_subplot(111)
            Zmodel = self.fit.Z_model if self.fit else None
            plot_nyquist(ax, self.frequency, self.Z, Zmodel,
                         equal_aspect=not self.autoscale.get())
        elif pt == "Bode":
            gs = self.figure.add_gridspec(2, 1, height_ratios=[2, 1],
                                          hspace=0.08)
            ax1 = self.figure.add_subplot(gs[0])
            ax2 = self.figure.add_subplot(gs[1], sharex=ax1)
            Zmodel = self.fit.Z_model if self.fit else None
            plot_bode(ax1, ax2, self.frequency, self.Z, Zmodel)
        elif pt == "Residuals":
            ax = self.figure.add_subplot(111)
            if self.fit is None:
                ax.text(0.5, 0.5, "Run a fit to see residuals",
                        ha="center", va="center", transform=ax.transAxes)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                plot_residuals(ax, self.frequency, self.fit)
        elif pt == "Kramers-Kronig":
            ax = self.figure.add_subplot(111)
            if self.kk is None:
                ax.text(0.5, 0.5, "Run the KK test to see residuals",
                        ha="center", va="center", transform=ax.transAxes)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                plot_kk(ax, self.frequency, self.kk)
        elif pt == "DRT":
            ax = self.figure.add_subplot(111)
            if self.drt is None:
                ax.text(0.5, 0.5, "Compute the DRT to see the distribution",
                        ha="center", va="center", transform=ax.transAxes)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                plot_drt_spectrum(ax, self.drt, x_mode=self.drt_x_mode.get(),
                                  credible=self.drt_credible,
                                  peaks=self.drt_peaks)
        elif pt == "Lin-KK":
            ax = self.figure.add_subplot(111)
            if self.lin_kk is None:
                ax.text(0.5, 0.5, "Run the Lin-KK test (PyLib tab) to see the fit",
                        ha="center", va="center", transform=ax.transAxes)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                plot_lin_kk(ax, self.frequency, self.Z, self.lin_kk,
                            equal_aspect=not self.autoscale.get())
        elif pt == "Schematic":
            ax = self.figure.add_subplot(111)
            if self.circuit is None:
                ax.text(0.5, 0.5, "Parse a circuit to see its schematic",
                        ha="center", va="center", transform=ax.transAxes)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                values = self.param_table.values() if self.param_table._rows else None
                draw_schematic(ax, self.circuit.tree, values=values,
                               title=self.circuit.text)

        # autoscale the view tightly to the data (unless disabled); the
        # schematic has hand-placed limits, so leave it alone.
        if self.autoscale.get() and pt != "Schematic":
            for ax in self.figure.axes:
                autoscale_tight(ax)
        self.figure.tight_layout()
        self.canvas.draw()

    def _on_lam_slide(self, val):
        # only recompute when the DRT plot is active and a DRT exists
        if self.plot_type.get() == "DRT" and self.drt is not None:
            self.run_drt()

    def _on_hover(self, event):
        if event.inaxes is None or self.Z is None:
            return
        x, y = event.xdata, event.ydata
        self.set_status(f"cursor: x={x:.4g}, y={y:.4g}")

    # ------------------------------------------------------------------ #
    # background task runner                                              #
    # ------------------------------------------------------------------ #
    def _run_async(self, fn, on_done, busy_label):
        if self._busy:
            messagebox.showinfo("Busy", "A computation is already running.")
            return
        self._busy = True
        self.set_status(busy_label)
        self.config(cursor="watch")
        self._worker_result = {}
        self._worker_error = {}

        def worker():
            try:
                self._worker_result["res"] = fn()
            except Exception as e:  # noqa: BLE001
                self._worker_error["err"] = e

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        self.after(80, self._poll_worker, t, on_done)

    def _poll_worker(self, t, on_done):
        if t.is_alive():
            self.after(80, self._poll_worker, t, on_done)
            return
        self._busy = False
        self.config(cursor="")
        if "err" in self._worker_error:
            messagebox.showerror("Error", str(self._worker_error["err"]))
            self.set_status("Error during computation")
        elif "res" in self._worker_result:
            on_done(self._worker_result["res"])

    # ------------------------------------------------------------------ #
    # export                                                              #
    # ------------------------------------------------------------------ #
    def export_csv(self):
        if self.Z is None:
            messagebox.showinfo("Export", "No data loaded.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        Zmodel = self.fit.Z_model if self.fit else None
        write_csv(path, self.frequency, self.Z, Zmodel)
        self.set_status(f"Exported {path}")

    def export_figures(self):
        if self.Z is None:
            messagebox.showinfo("Export", "No data loaded.")
            return
        d = filedialog.askdirectory(title="Choose output folder")
        if not d:
            return
        saved = []
        # save the three main views
        fig = Figure(figsize=(6.5, 5), dpi=130)
        ax = fig.add_subplot(111)
        plot_nyquist(ax, self.frequency, self.Z,
                     self.fit.Z_model if self.fit else None)
        p = os.path.join(d, "nyquist.png")
        fig.savefig(p, dpi=130, bbox_inches="tight")
        saved.append(p)

        fig2 = Figure(figsize=(6.5, 5), dpi=130)
        gs = fig2.add_gridspec(2, 1, height_ratios=[2, 1], hspace=0.08)
        ax1 = fig2.add_subplot(gs[0])
        ax2 = fig2.add_subplot(gs[1], sharex=ax1)
        plot_bode(ax1, ax2, self.frequency, self.Z,
                  self.fit.Z_model if self.fit else None)
        p2 = os.path.join(d, "bode.png")
        fig2.savefig(p2, dpi=130, bbox_inches="tight")
        saved.append(p2)

        if self.drt is not None:
            fig3 = Figure(figsize=(6.5, 4), dpi=130)
            ax3 = fig3.add_subplot(111)
            plot_drt(ax3, self.drt)
            p3 = os.path.join(d, "drt.png")
            fig3.savefig(p3, dpi=130, bbox_inches="tight")
            saved.append(p3)
        self.set_status("Saved: " + ", ".join(os.path.basename(s) for s in saved))
        messagebox.showinfo("Export", "Saved:\n" + "\n".join(saved))

    def _build_report_sections(self):
        """Assemble the structured report sections (used by all export
        formats: HTML, Word, PDF)."""
        sections = []

        data_lines = [
            f"Source: {self.data if isinstance(self.data, str) else 'data'}",
            f"Points: {len(self.frequency)}",
            f"Frequency range: {self.frequency.min():.4g} – "
            f"{self.frequency.max():.4g} Hz",
            f"Preprocessing: {self.pp_summary.get()}",
        ]
        sections.append({"heading": "Data", "lines": data_lines})

        # Nyquist + Bode figures
        fig1 = Figure(figsize=(6.5, 5), dpi=120)
        plot_nyquist(fig1.add_subplot(111), self.frequency, self.Z,
                     self.fit.Z_model if self.fit else None)
        fig2 = Figure(figsize=(6.5, 5), dpi=120)
        gs = fig2.add_gridspec(2, 1, height_ratios=[2, 1], hspace=0.08)
        ax1 = fig2.add_subplot(gs[0])
        ax2 = fig2.add_subplot(gs[1], sharex=ax1)
        plot_bode(ax1, ax2, self.frequency, self.Z,
                  self.fit.Z_model if self.fit else None)
        sections.append({"heading": "Impedance plots", "figures": [fig1, fig2]})

        if self.fit is not None:
            sections.append({"heading": "Equivalent-circuit fit",
                             "lines": self.fit.summary_lines()})
            fig3 = Figure(figsize=(6.5, 4), dpi=120)
            plot_residuals(fig3.add_subplot(111), self.frequency, self.fit)
            sections.append({"heading": "Fit residuals",
                             "figures": [fig3]})
        elif self.circuit is not None:
            sections.append({"heading": "Equivalent-circuit fit",
                             "lines": [f"Circuit: {self.circuit.text}",
                                       "(no fit performed)"]})

        if self.kk is not None:
            sections.append({"heading": "Kramers-Kronig validation",
                             "lines": self.kk.summary_lines()})
            fig4 = Figure(figsize=(6.5, 3.4), dpi=120)
            plot_kk(fig4.add_subplot(111), self.frequency, self.kk)
            sections.append({"heading": "Kramers-Kronig residuals",
                             "figures": [fig4]})

        if self.drt is not None:
            sections.append({"heading": "DRT analysis",
                             "lines": self.drt.summary_lines()})
            fig5 = Figure(figsize=(6.5, 4), dpi=120)
            plot_drt(fig5.add_subplot(111), self.drt,
                     x_mode=self.drt_x_mode.get())
            sections.append({"heading": "Distribution of relaxation times",
                             "figures": [fig5]})

        if self.autofit is not None:
            sections.append({"heading": "Automatic model selection",
                             "lines": self.autofit.ranking_lines()})

        return sections

    def _choose_report_format(self):
        """Dialog asking which report format to produce.  Returns 'html',
        'docx', 'pdf' or None."""
        dlg = tk.Toplevel(self)
        dlg.title("Report format")
        dlg.transient(self)
        dlg.grab_set()
        f = ttk.Frame(dlg, padding=12)
        f.pack()
        ttk.Label(f, text="Choose the report format (an Excel workbook\n"
                          "is always exported alongside it):",
                  justify="left").pack(anchor="w", pady=(0, 6))
        fmt = tk.StringVar(value="pdf")
        ttk.Radiobutton(f, text="PDF (.pdf)", variable=fmt,
                        value="pdf").pack(anchor="w")
        ttk.Radiobutton(f, text="Microsoft Word (.docx)", variable=fmt,
                        value="docx").pack(anchor="w")
        ttk.Radiobutton(f, text="HTML (.html)", variable=fmt,
                        value="html").pack(anchor="w")
        result = {}

        def ok():
            result["fmt"] = fmt.get()
            dlg.destroy()

        btns = ttk.Frame(f)
        btns.pack(fill="x", pady=(10, 0))
        ttk.Button(btns, text="OK", command=ok).pack(side="left")
        ttk.Button(btns, text="Cancel", command=dlg.destroy).pack(side="right")
        self.wait_window(dlg)
        return result.get("fmt")

    def export_report(self):
        if self.Z is None:
            messagebox.showinfo("Export", "No data loaded.")
            return
        fmt = self._choose_report_format()
        if not fmt:
            return
        exts = {"html": ".html", "docx": ".docx", "pdf": ".pdf"}
        ftypes = {"html": [("HTML", "*.html")],
                  "docx": [("Word document", "*.docx")],
                  "pdf": [("PDF", "*.pdf")]}
        path = filedialog.asksaveasfilename(
            defaultextension=exts[fmt], filetypes=ftypes[fmt],
            title="Save report")
        if not path:
            return

        sections = self._build_report_sections()
        title = "EIS Analysis Report"

        try:
            if fmt == "html":
                write_html_report(path, title, sections)
            elif fmt == "docx":
                write_docx_report(path, title, sections)
            else:
                write_pdf_report(path, title, sections)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Export error", str(e))
            return

        # always write the Excel workbook alongside the report
        xlsx_path = os.path.splitext(path)[0] + ".xlsx"
        try:
            self._write_workbook(xlsx_path)
        except Exception as e:  # noqa: BLE001
            messagebox.showwarning(
                "Excel export", f"Report written, but the Excel workbook "
                                f"could not be created:\n{e}")
            self.set_status(f"Report written to {path}")
            return

        self.set_status(f"Report written to {path} (+ {xlsx_path})")
        messagebox.showinfo(
            "Export", f"Report written to:\n{path}\n\n"
                      f"Excel workbook written to:\n{xlsx_path}")

    def _write_workbook(self, path):
        """Write the full Excel workbook for the current state."""
        write_excel(
            path,
            frequency=self.frequency, Z=self.Z,
            Z_model=self.fit.Z_model if self.fit else None,
            fit=self.fit,
            kk=self.kk,
            drt=self.drt,
            autofit=self.autofit,
            circuit_units=self.circuit.units() if self.circuit else None,
        )

    def export_excel(self):
        if self.Z is None:
            messagebox.showinfo("Export", "No data loaded.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel workbook", "*.xlsx")])
        if not path:
            return
        try:
            self._write_workbook(path)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Export error", str(e))
            return
        self.set_status(f"Excel workbook written to {path}")
        messagebox.showinfo("Export", f"Excel workbook written to\n{path}")

    # ------------------------------------------------------------------ #
    # help                                                                #
    # ------------------------------------------------------------------ #
    def show_syntax_help(self):
        msg = (
            "Circuit syntax\n"
            "--------------\n"
            "  Series   :  -   (e.g. R0 - R1/C1)\n"
            "  Parallel :  /   (e.g. R1/C1)\n"
            "  Grouping :  ( ) (e.g. R0-(C1/(R1+W1)))\n\n"
            "Elements and their parameters:\n"
            "  R   resistor (Ω)\n"
            "  C   capacitor (F)\n"
            "  L   inductor (H)\n"
            "  Q   constant phase element (Q in S·sⁿ, n)\n"
            "  W   semi-infinite Warburg (W in Ω·s⁻⁰·⁵)\n"
            "  Wo  finite Warburg, open (Wo, tau_o)\n"
            "  Ws  finite Warburg, short (Ws, tau_s)\n"
            "  G   Gerischer (G, K)\n"
            "  Gs  finite Gerischer (RG, tG, phi)\n"
            "  La  modified inductance (La, a)\n"
            "  T   porous electrode, Paasch (d, rho1, rho2, k, Kd)\n\n"
            "An optional index follows each symbol (R0, R1, C1, …).\n"
            "If omitted, the next free index is assigned automatically.\n\n"
            "Examples:\n"
            "  R0-Q1/R1-W1        Randles cell (CPE + Warburg)\n"
            "  R0-R1/C1-R2/C2     two RC time constants\n"
            "  R0-Q1              blocking electrode")
        messagebox.showinfo("Circuit syntax", msg)

    def show_about(self):
        from eis import __version__
        messagebox.showinfo(
            "About",
            f"EIS Analyzer v{__version__}\n\n"
            "A comprehensive tool for Electrochemical Impedance\n"
            "Spectroscopy: data loading, equivalent-circuit fitting,\n"
            "Kramers-Kronig validation and DRT analysis.")


def _is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def main():
    app = EISApp()
    app.mainloop()


if __name__ == "__main__":
    main()
