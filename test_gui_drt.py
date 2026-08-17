"""Headless GUI smoke test for the DRT tab (run under xvfb)."""

import os
import tempfile

import numpy as np

from eis.simulation import simulate
from eis.drt_tools import compute_drt, peak_analysis, bayesian_ci, bht_quality


def main():
    import main as m

    app = m.EISApp()

    # 1. the DRT tab and its widgets must exist
    assert hasattr(app, "drt_book"), "DRT notebook missing"
    assert hasattr(app, "drt_report_text"), "DRT report text missing"
    assert hasattr(app, "drt_report_fig"), "DRT report figure missing"
    assert hasattr(app, "drt_canvas"), "DRT analysis canvas missing"
    assert hasattr(app, "drt_text"), "DRT analysis text missing"
    print("  DRT tab widgets OK")

    # 2. load a two-RC spectrum and run the analysis synchronously
    fq, Z = simulate("R0-R1/C1-R2/C2",
                     {"R0": 10, "R1": 100, "C1": 1e-6, "R2": 500, "C2": 1e-4},
                     seed=0, noise_pct=0.5)
    app._set_data(fq, Z, "test")
    d = compute_drt(fq, Z, rbf="Gaussian", shape=0.5,
                    data_use="Combined Re-Im",
                    inductance="Fitting w/o Inductance", deriv_order=2,
                    lambda_method="GCV")
    ci = bayesian_ci(d)
    pk = peak_analysis(d, n_peaks=2)
    b = bht_quality(d)
    app.drt, app.drt_credible, app.drt_peaks, app.drt_bht = d, ci, pk, b

    # 3. exercise the report machinery
    app._drt_show_analysis()
    app.refresh_drt_report()
    text = app._assemble_drt_report()
    for token in ["MODEL & EQUATIONS", "Tikhonov", "METHOD OF CALCULATION",
                  "RESULTS", "DETECTED PEAKS", "Bayesian Hilbert Transform"]:
        assert token in text, token
    print("  DRT report text OK")

    # 4. build export sections (with figures)
    secs = app._build_drt_report_sections()
    headings = [s["heading"] for s in secs]
    assert any("Peak" in h for h in headings)
    assert any("figures" in s for s in secs)
    print("  DRT report sections OK (headings:", ", ".join(headings)[:80], "…)")

    # 5. render the in-tab report figures
    app._render_drt_report_figures()
    print("  DRT report figures rendered OK")

    # 6. write the DRT Excel workbook
    d0 = tempfile.mkdtemp()
    xp = os.path.join(d0, "drt.xlsx")
    app._write_drt_workbook(xp)
    assert os.path.getsize(xp) > 500, xp
    print("  DRT Excel workbook OK")

    # 7. write the full report (HTML) using the section builder directly
    from eis.report import write_html_report
    hp = os.path.join(d0, "drt_report.html")
    write_html_report(hp, "DRT Analysis Report", secs)
    assert os.path.getsize(hp) > 500, hp
    print("  DRT HTML report OK")

    # 8. reset on new data
    app._set_data(fq, Z, "test2")
    assert app.drt is None and app.drt_peaks is None
    assert app.drt_bht is None and app.drt_credible is None
    print("  DRT state reset OK")

    app.destroy()
    print("ALL DRT GUI TESTS PASSED")


if __name__ == "__main__":
    main()
