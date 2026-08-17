"""
eis_analyzer — a comprehensive Electrochemical Impedance Spectroscopy (EIS)
analysis and equivalent-circuit fitting package.

Modules
-------
elements          : impedance definitions of circuit elements (R, C, L, Q, W, ...)
circuit           : equivalent-circuit parser and evaluator
data              : impedance data loading / saving and column detection
fitting           : nonlinear least-squares complex fitting engine
kramers_kronig    : linear Kramers-Kronig (Voigt measurement-model) validation
drt               : distribution of relaxation times (Tikhonov-regularised)
simulation        : synthetic impedance data generation
schematic         : circuit layout and schematic rendering
netlist           : series-parallel reduction (for the graphical editor)
library           : catalogue of named equivalent circuits
autofit           : automatic model selection
preprocessing     : outlier removal / correction before fitting
report            : CSV / PNG / HTML / Word / PDF / Excel export
"""

from .elements import (ELEMENTS, ELEMENT_ORDER, impedance_of_element,
                       equivalent_capacitance)
from .circuit import Circuit, parse_circuit, evaluate_circuit, CircuitError
from .data import load_impedance, parse_impedance_text, save_impedance, detect_columns
from .fitting import fit_circuit, FitResult, WEIGHT_MODES
from .kramers_kronig import kramers_kronig_test, KKResult
from .drt import (compute_drt, DRTResult, peak_analysis, PeakResult,
                   bayesian_ci, bht_quality, BHTResult,
                   drt_report_text, drt_report_sections,
                   RBF_TYPES, DATA_USE_MODES, INDUCTANCE_MODES, LAMBDA_METHODS)
from .simulation import simulate, demo_datasets, DEMO_DATASETS
from .schematic import layout_tree, draw_schematic
from .netlist import reduce_series_parallel, NotSeriesParallel
from .library import CIRCUIT_LIBRARY, LIBRARY_CATEGORIES
from .autofit import auto_fit, AutoFitResult, ModelScore
from .preprocessing import find_outliers, remove_outliers, correct_outliers, clean_spectrum
from .pylib import (
    rmse, crop_frequencies, ignore_below_x,
    calc_mu, get_tc_distribution, fit_lin_kk, eval_lin_kk,
    residuals_lin_kk, lin_kk, LinKKResult,
    kk_integral_relations, measurement_model, MeasurementModelResult,
    read_file, INSTRUMENTS,
)
from .report import (write_csv, write_html_report, write_docx_report,
                     write_pdf_report, write_excel)

__version__ = "1.3.0"

__all__ = [
    "ELEMENTS", "ELEMENT_ORDER", "impedance_of_element",
    "equivalent_capacitance",
    "Circuit", "parse_circuit", "evaluate_circuit", "CircuitError",
    "load_impedance", "parse_impedance_text", "save_impedance", "detect_columns",
    "fit_circuit", "FitResult", "WEIGHT_MODES",
    "kramers_kronig_test", "KKResult",
    "compute_drt", "DRTResult", "peak_analysis", "PeakResult",
    "bayesian_ci", "bht_quality", "BHTResult",
    "drt_report_text", "drt_report_sections",
    "RBF_TYPES", "DATA_USE_MODES", "INDUCTANCE_MODES", "LAMBDA_METHODS",
    "simulate", "demo_datasets", "DEMO_DATASETS",
    "layout_tree", "draw_schematic",
    "reduce_series_parallel", "NotSeriesParallel",
    "CIRCUIT_LIBRARY", "LIBRARY_CATEGORIES",
    "auto_fit", "AutoFitResult", "ModelScore",
    "find_outliers", "remove_outliers", "correct_outliers", "clean_spectrum",
    "rmse", "crop_frequencies", "ignore_below_x",
    "calc_mu", "get_tc_distribution", "fit_lin_kk", "eval_lin_kk",
    "residuals_lin_kk", "lin_kk", "LinKKResult",
    "kk_integral_relations", "measurement_model", "MeasurementModelResult",
    "read_file", "INSTRUMENTS",
    "write_csv", "write_html_report", "write_docx_report",
    "write_pdf_report", "write_excel",
]
