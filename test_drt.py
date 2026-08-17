"""Headless tests for the comprehensive DRT module (eis.drt_tools)."""

import os
import tempfile

import numpy as np

from eis.simulation import simulate
from eis.drt_tools import (
    compute_drt, peak_analysis, bayesian_ci, bht_quality,
    drt_report_text, drt_report_sections,
    RBF_TYPES, DATA_USE_MODES, INDUCTANCE_MODES, LAMBDA_METHODS,
)


def test_drt_core():
    fq, Z = simulate("R0-R1/C1-R2/C2",
                     {"R0": 10, "R1": 100, "C1": 1e-6, "R2": 500, "C2": 1e-4},
                     seed=0, noise_pct=0.5)
    d = compute_drt(fq, Z)
    assert d.gamma.shape == d.tau.shape
    assert np.allclose(d.frequency, 1.0 / (2.0 * np.pi * d.tau))
    assert d.rms < 3.0, d.rms
    assert len(d.peaks) >= 2, d.peaks
    # the two peaks should be near tau = 1e-4 and 5e-2
    taus = d.tau[d.peaks]
    assert any(abs(np.log10(t / 1e-4)) < 0.5 for t in taus)
    assert any(abs(np.log10(t / 5e-2)) < 0.5 for t in taus)
    # R_inf should be close to 10
    assert abs(d.r_inf - 10.0) < 5.0, d.r_inf
    print(f"  DRT core OK (rms={d.rms:.3f}%, peaks={len(d.peaks)}, "
          f"R_inf={d.r_inf:.2f}, lam={d.lam:.3g})")


def test_drt_rbf_types():
    fq, Z = simulate("R0-R1/C1", {"R0": 5, "R1": 200, "C1": 1e-5},
                     seed=1, noise_pct=0.5)
    for rbf in RBF_TYPES:
        d = compute_drt(fq, Z, rbf=rbf)
        assert d.rms < 10.0, (rbf, d.rms)
        assert len(d.peaks) >= 1, (rbf, d.peaks)
    print("  RBF types OK")


def test_drt_data_use_and_inductance():
    fq, Z = simulate("R0-R1/C1", {"R0": 5, "R1": 200, "C1": 1e-5},
                     seed=1, noise_pct=0.5)
    for du in DATA_USE_MODES:
        d = compute_drt(fq, Z, data_use=du)
        assert d.rms < 12.0, (du, d.rms)
    for ind in INDUCTANCE_MODES:
        d = compute_drt(fq, Z, inductance=ind)
        assert d.rms < 12.0, (ind, d.rms)
    print("  data_use / inductance OK")


def test_drt_lambda_methods():
    fq, Z = simulate("R0-R1/C1-R2/C2",
                     {"R0": 10, "R1": 100, "C1": 1e-6, "R2": 500, "C2": 1e-4},
                     seed=0, noise_pct=0.5)
    for m in LAMBDA_METHODS:
        d = compute_drt(fq, Z, lambda_method=m, lam=1e-3 if m == "Custom" else None)
        assert d.rms < 5.0, (m, d.rms)
        assert d.lam > 0
    print("  lambda methods OK")


def test_drt_peak_analysis():
    fq, Z = simulate("R0-R1/C1-R2/C2",
                     {"R0": 10, "R1": 100, "C1": 1e-6, "R2": 500, "C2": 1e-4},
                     seed=0, noise_pct=1.0)
    d = compute_drt(fq, Z)
    pk = peak_analysis(d, n_peaks=2)
    assert len(pk.peaks) == 2
    areas = sorted(p["area (Ω)"] for p in pk.peaks)
    assert 50 < areas[0] < 400, areas   # ~100
    assert 300 < areas[1] < 800, areas  # ~500
    # integration areas should also be sane
    aint = sorted(p["area_int (Ω)"] for p in pk.peaks)
    assert 50 < aint[0] < 400 and 300 < aint[1] < 800, aint
    print(f"  peak analysis OK (areas={areas}, int={aint})")


def test_drt_bayesian_ci_and_bht():
    fq, Z = simulate("R0-R1/C1-R2/C2",
                     {"R0": 10, "R1": 100, "C1": 1e-6, "R2": 500, "C2": 1e-4},
                     seed=0, noise_pct=0.5)
    d = compute_drt(fq, Z)
    ci = bayesian_ci(d)
    assert ci is not None and ci.shape == d.tau.shape
    b = bht_quality(d)
    assert 0.0 <= b.S1 <= 1.0 and 0.0 <= b.S3 <= 1.0
    assert 0.0 <= b.SHD <= 1.0 and b.SJSD >= 0.0
    print(f"  bayesian CI + BHT OK (S1={b.S1:.3f}, S3={b.S3:.3f}, "
          f"SHD={b.SHD:.3f})")


def test_drt_report_text_and_sections():
    fq, Z = simulate("R0-R1/C1-R2/C2",
                     {"R0": 10, "R1": 100, "C1": 1e-6, "R2": 500, "C2": 1e-4},
                     seed=0, noise_pct=0.5)
    d = compute_drt(fq, Z)
    pk = peak_analysis(d, n_peaks=2)
    b = bht_quality(d)
    text = drt_report_text(d, peaks=pk, bht=b)
    for token in ["MODEL & EQUATIONS", "Tikhonov", "METHOD OF CALCULATION",
                  "RESULTS", "DETECTED PEAKS", "Bayesian Hilbert Transform"]:
        assert token in text, token
    # numbers substituted
    assert f"λ = {d.lam:.4g}" in text or "λ selection" in text
    secs = drt_report_sections(d, peaks=pk, bht=b)
    headings = [s["heading"] for s in secs]
    assert any("Peak" in h for h in headings)
    assert any("Hilbert" in h for h in headings)
    print("  report text / sections OK")


def test_drt_report_export():
    try:
        from eis.report import write_html_report, write_docx_report, \
            write_pdf_report
    except ImportError:
        print("  report export skipped (optional deps missing)")
        return
    fq, Z = simulate("R0-R1/C1-R2/C2",
                     {"R0": 10, "R1": 100, "C1": 1e-6, "R2": 500, "C2": 1e-4},
                     seed=0, noise_pct=0.5)
    d = compute_drt(fq, Z)
    pk = peak_analysis(d, n_peaks=2)
    b = bht_quality(d)
    secs = drt_report_sections(d, peaks=pk, bht=b)

    from matplotlib.figure import Figure
    import matplotlib
    matplotlib.use("Agg")
    # add a figure section (simulating the GUI export)
    fig = Figure(figsize=(6, 3), dpi=100)
    ax = fig.add_subplot(111)
    ax.plot(d.tau, d.gamma)
    secs = secs + [{"heading": "DRT figures", "figures": [fig]}]

    d0 = tempfile.mkdtemp()
    for ext, fn in ((".html", write_html_report),
                    (".docx", write_docx_report),
                    (".pdf", write_pdf_report)):
        p = os.path.join(d0, "drt" + ext)
        fn(p, "DRT Analysis Report", secs)
        assert os.path.getsize(p) > 500, p
    print("  DRT report export (html/docx/pdf) OK")


if __name__ == "__main__":
    test_drt_core()
    test_drt_rbf_types()
    test_drt_data_use_and_inductance()
    test_drt_lambda_methods()
    test_drt_peak_analysis()
    test_drt_bayesian_ci_and_bht()
    test_drt_report_text_and_sections()
    test_drt_report_export()
    print("ALL DRT TESTS PASSED")
