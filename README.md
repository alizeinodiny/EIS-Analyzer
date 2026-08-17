# EIS Analyzer

A comprehensive, self-contained desktop application for **Electrochemical
Impedance Spectroscopy** (EIS): data loading, equivalent-circuit fitting,
Kramers–Kronig validation, Distribution of Relaxation Times (DRT) analysis and
report export. It ships as a clean, modular Python package with a native
Tkinter GUI — no external GUI framework or paid software required.

```
python3 main.py
```

> Requires Python 3.8+ with **NumPy**, **SciPy** and **Matplotlib** (see
> `requirements.txt`). Tkinter ships with CPython on all major platforms.

---

## Features

| Area | What it does |
|------|--------------|
| **Data I/O** | Load CSV / TSV / whitespace / semicolon files; auto-detect columns from headers (`freq`, `Z'`, `Z''`, `|Z|`, `phase`), or assign them manually; paste data; save standardised data. |
| **Preprocessing** | *Before fitting*: three modes — **Default** (no change), **Remove outliers** (delete bad points) or **Correct outliers** (restore a point to the data path from its left/right neighbours), with an adjustable sensitivity and an **Apply** button. Fitting, KK, DRT and auto-fit all operate on the processed data; unprocessed data is shown unchanged if nothing is selected. |
| **Simulation** | Generate synthetic spectra for any circuit with user noise, or load built-in demo datasets (Randles, two-RC, blocking electrode, Gerischer). |
| **Circuit library** | A catalogue of **122** named, categorised circuits — fundamentals, one/two/three/four time constants (ideal and CPE-depressed), Warburg & finite-length diffusion, Gerischer, inductive, nested coatings, battery/porous-electrode (Li-ion, SOFC, Paasch **T**), mixed RC/RQ and solid-electrolyte models — with schematic previews and default parameters; pick one and apply it instantly. |
| **Graphical editor** | Build circuits *graphically*: add elements in series or parallel, see the live schematic and the generated circuit string, then apply it. |
| **Circuit builder** | Free-form circuit strings (`R0-Q1/R1-W1`) plus a click-to-insert element palette (R, C, L, Q, W, Wo, Ws, G); automatic parameter indexing. |
| **Fitting** | Complex nonlinear least-squares (scipy `least_squares`, `trf` with bounds); unit / modulus / proportional weighting; per-parameter *fix*; automatic covariance, standard errors, correlations, χ², AIC/BIC. |
| **Automatic model selection** | Fits the whole 122-circuit library to the data and ranks the models by AIC (with random-restart initial guesses). Each model also gets a **matching percentage** (0–100 %) combining the fit RMS with the per-element percentage errors and their **sum**, colour-graded **green** (best, ≥ 80 %), **yellow** (medium) or **red** (poor, < 40 %), with a match-details panel showing every element's error next to the ranked table. |
| **Kramers–Kronig** | Linear Voigt "measurement model" test with relative residual diagnostics; the report states whether the data are **VALID / INVALID** together with the residual value and threshold. |
| **DRT** | Tikhonov-regularised ridge inversion of `Z(f) = R∞ + jωL₀ + ∫ γ(log τ)/(1+j2πfτ) d log τ` with automatic λ selection (L-curve, GCV, mGCV, k-fold CV or custom), manual logarithmic λ slider, 1st/2nd-derivative smoothing, optional non-negativity, peak annotation, and a choice of x-axis — **ln τ**, **log₁₀ τ** or **log₁₀ f** (f = 1/2πτ). |
| **DRT tab** | A full DRTtools-style analysis tab (following the uploaded *ACS Electrochemistry* DRTtools tutorial and the Plank et al. 2024 J. Power Sources review): **radial-basis-function / piecewise-linear discretisation** (Gaussian, C2/C4/C6 Matérn, inverse-quadratic/multiquadric, Cauchy, PWL), **data use** (Re, Im, or combined), **inductance handling** (without, with L₀, discard inductive points), **λ selection**, **peak analysis** (skewed-Gaussian fit with peak areas), **Bayesian credible intervals**, and **Bayesian Hilbert-transform data-quality scores** (S₁σ…S₃σ, Sμ, S_HD, S_JSD). The tab shows the DRT spectrum with credible band, the fitted Nyquist/Bode, and the BHT residuals, plus a **Report** sub-tab and a **Reference** sub-tab with all equations. |
| **DRT report export** | `File → Report (DRT)…` exports the DRT analysis — spectrum, fitted Nyquist/Bode, peak table, quality scores, methods & equations — in **HTML, Word or PDF** (your choice), with the Excel workbook (DRT distribution, fitted EIS, peaks, BHT scores) written alongside. |
| **Visualisation** | Nyquist, Bode (|Z| & phase), fit residuals, Kramers–Kronig residuals, DRT, Lin-KK, and circuit schematic — all with the standard matplotlib zoom/pan toolbar. An **Autoscale** toggle (default on) fits each chart tightly to its data range (axes span the data with only a small margin); turn it off to keep the equal-aspect Nyquist/Lin-KK view or to preserve a manual zoom across redraws. |
| **PyLib tab** | Algorithms and equations implemented following the uploaded `impedance.py` documentation (Murbach et al., JOSS 2020): the **Lin-KK** validation method (Schönleber et al. 2014, with the μ metric and automatic M selection), the Voigt **measurement model**, the direct **Kramers–Kronig integral relations**, the **preprocessing** functions (`cropFrequencies`, `ignoreBelowX`), **instrument file readers** (ZPlot, Gamry, Parstat, BioLogic, Autolab, CH Instruments, VersaStudio, PowerSuite), the `rmse` metric and the χ² objective — plus three extra circuit elements (finite **Gerischer Gs**, modified inductance **La**, porous-electrode **T**). A built-in **Report** sub-tab shows all the equations, a log of every operation you perform, the step-by-step **method of calculation** with your own data/parameters substituted in, the results, and the figures. |
| **PyLib report export** | `File → Report (PyLib)…` exports this report — equations, operations, method of calculation and graphs — in **HTML, Word or PDF** (your choice), with the Excel workbook written alongside. |
| **Report** | A dedicated report section with fit statistics (χ², AIC/BIC, RMS), parameter values ± errors, derived quantities (effective capacitance, RC time constants), KK validity, Lin-KK and DRT results, plus a fit-parameter table and schematic tabs. |
| **Export** | Reports in **HTML, Microsoft Word (.docx) or PDF** (your choice), and an **Excel (.xlsx) workbook** — with Nyquist/Bode charts, the data, fit results and statistics — that is always written alongside the report. Plus CSV and publication PNG figures. |

---

## Circuit syntax

| Operator | Meaning |
|----------|---------|
| `-`      | series |
| `/`      | parallel |
| `( )`    | grouping |

Elements and their parameters:

| Symbol | Element | Parameters |
|--------|---------|------------|
| `R`  | Resistor | R (Ω) |
| `C`  | Capacitor | C (F) |
| `L`  | Inductor | L (H) |
| `Q`  | Constant-phase element | Q (S·sⁿ), n |
| `W`  | Semi-infinite Warburg | W (Ω·s⁻⁰·⁵) |
| `Wo` | Finite Warburg, open | Wo, tau_o (s) |
| `Ws` | Finite Warburg, short | Ws, tau_s (s) |
| `G`  | Gerischer | G (S·s⁰·⁵), K (s⁻¹) |

Examples:

```
R0-Q1/R1-W1        Randles cell (solution resistance, CPE||R, Warburg)
R0-R1/C1-R2/C2     two series RC time constants
R0-Q1              blocking electrode
R0-(C1/(R1+W1))    nested example
```

An optional integer index follows each symbol (`R0`, `R1`, `C1`, …); if omitted
the next free index is assigned automatically.

---

## Typical workflow

1. **Load** a data file (`File → Load data…`), paste data, or pick a **demo**
   dataset / **simulate** your own.
2. (Optional) **Preprocess**: pick *Default / Remove outliers / Correct
   outliers*, set the sensitivity, and press **Apply**. The chart, and every
   subsequent operation, uses the processed data.
3. Choose a circuit: pick one from the **Circuit library**, **build one
   graphically** in the editor, or type it and press **Parse**. The schematic
   updates live and the parameter table fills with defaults and units.
4. (Optional) press **Guess** to seed parameters from the data shape, then
   double-click any value to fine-tune it; click the **Fix** column to hold a
   parameter constant.
5. Fit either **manually** (`▶ Run fit`, F5) or let the program decide with
   **Auto-fit** (Automatic model selection), which ranks every library circuit
   by AIC and applies the best one.
6. Inspect the **Report** tab (fit values, errors, statistics, derived
   quantities, KK validity) and the **Fit table** and **Schematic** tabs.
7. Run the **KK test** and **DRT** analyses from the Analysis menu or toolbar.
8. **Export**: reports in HTML / Word / PDF (with the Excel workbook written
   automatically alongside), plus CSV and PNG figures.

---

## Package layout

```
eis_analyzer/
├── main.py                 # the GUI application (entry point)
├── eis/
│   ├── __init__.py         # public API
│   ├── elements.py         # R, C, L, Q, W, Wo, Ws, G impedance models
│   ├── circuit.py          # circuit parser + evaluator + metadata
│   ├── data.py             # loading / parsing / column detection / saving
│   ├── fitting.py          # complex NLLS engine + statistics
│   ├── kramers_kronig.py   # Voigt measurement-model KK test
│   ├── drt.py              # DRT front-end (compat wrapper)
│   ├── drt_tools.py        # DRT: Tikhonov + RBF/PWL, λ selection, peak
│   │                       #   analysis, Bayesian CI, BHT quality, report
│   ├── simulation.py       # synthetic data + demo datasets
│   ├── preprocessing.py    # outlier removal / correction before fitting
│   ├── schematic.py        # circuit layout + schematic rendering
│   ├── netlist.py          # series-parallel reduction (graphical editor)
│   ├── library.py          # catalogue of named equivalent circuits
│   ├── autofit.py          # automatic model selection (AIC ranking)
│   ├── pylib.py            # Lin-KK, measurement model, KK integrals,
│   │                       #   preprocessing & instrument readers (impedance.py)
│   └── report.py           # CSV / HTML / Word / PDF / Excel export
├── test_core.py            # headless correctness tests for the core
└── requirements.txt
```

The scientific core (`eis/`) is fully decoupled from the GUI and can be used as
a standalone library:

```python
from eis import fit_circuit, kramers_kronig_test, compute_drt

res = fit_circuit("R0-Q1/R1-W1", frequency, Z)      # complex fit
print(res.summary_lines())
kk  = kramers_kronig_test(frequency, Z)              # KK compliance
drt = compute_drt(frequency, Z)                      # DRT with auto lambda
```

---

## Method notes

- **Fitting** minimises the sum of squared *complex* residuals
  `w·(Z_model − Z_data)` over both real and imaginary parts, where the weight
  `w` is `1`, `1/|Z|` (default, the standard EIS choice) or `1/|Z|²`. Parameter
  uncertainties come from the Jacobian at the solution; correlations and
  AIC/BIC are reported for model comparison.
- **Kramers–Kronig test** fits a series of logarithmically-spaced RC ("Voigt")
  elements to the complex data. Since a Voigt circuit is KK-compliant by
  construction, the relative residuals measure how consistent the data are with
  the KK relations — artefacts such as an offset in the imaginary part or drift
  give large residuals.
- **DRT** solves `min ‖Xγ − y‖² + λ²‖Lγ‖²` for `γ(ln τ)` on a radial-basis-
  function or piecewise-linear discretisation; λ is chosen by the L-curve
  corner, (modified) generalised cross-validation or k-fold cross-validation,
  or set manually.  A Laplace approximation gives Bayesian credible intervals
  and a Bayesian Hilbert-transform check scores the KK consistency of the data
  (S₁σ…S₃σ, Sμ, S_HD, S_JSD).

## Tests

```bash
python3 test_core.py      # core library tests
python3 test_drt.py       # DRT module tests (RBF/PWL, λ methods, peaks, BHT)
xvfb-run -a python3 test_gui_drt.py   # DRT tab / report GUI smoke test
```

`test_core.py` verifies the element models, parser, fitting (including
recovery of known parameters and fixed-parameter handling), the KK test on
compliant and corrupted data, the DRT, and data I/O.  `test_drt.py` covers the
full DRTtools-style DRT feature set, and `test_gui_drt.py` exercises the DRT
tab and its report export headlessly under Xvfb.
