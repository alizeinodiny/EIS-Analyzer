"""Headless correctness tests for the eis_analyzer core (no GUI)."""
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eis.elements import impedance_of_element, ELEMENTS
from eis.circuit import parse_circuit, evaluate_circuit, Circuit, CircuitError
from eis.data import parse_impedance_text, detect_columns
from eis.fitting import fit_circuit
from eis.kramers_kronig import kramers_kronig_test
from eis.drt import compute_drt
from eis.simulation import simulate, demo_datasets

freq = np.logspace(-2, 5, 71)
omega = 2 * np.pi * freq


def approx(a, b, tol=1e-9):
    return np.allclose(a, b, rtol=tol, atol=tol)


# 1. element sanity ---------------------------------------------------------
assert approx(impedance_of_element("R", [50], omega), np.full(omega.shape, 50 + 0j))
assert approx(impedance_of_element("C", [1e-6], omega), 1 / (1j * omega * 1e-6))
# Warburg: real part = W/sqrt(2 omega)
W = 120.0
assert approx(impedance_of_element("W", [W], omega).real, W / np.sqrt(2 * omega))
assert approx(impedance_of_element("W", [W], omega).imag, -W / np.sqrt(2 * omega))
# CPE at n=1 equals capacitor
assert approx(impedance_of_element("Q", [1e-6, 1.0], omega), 1 / (1j * omega * 1e-6))
print("elements OK")

# 2. circuit parsing / evaluation -------------------------------------------
t = parse_circuit("R0-R1/C1")
assert t[0] == "series" and t[1][0] == ("elem", "R", 0)
assert t[1][1][0] == "parallel"

# parallel R||C impedance matches product/sum
R1, C1 = 100.0, 1e-6
Zp = (R1 * (1 / (1j * omega * C1))) / (R1 + 1 / (1j * omega * C1))
assert approx(evaluate_circuit("R0-R1/C1", {"R0": 10, "R1": R1, "C1": C1}, omega), 10 + Zp)

# auto-index
c = Circuit("R-R/C")
assert c.parameter_names == ["R0", "R1", "C0"], c.parameter_names

# nested
Zn = evaluate_circuit("R0-(C1/(R1+W1))",
                      {"R0": 5, "C1": 1e-6, "R1": 50, "W1": 30.0}, omega)
assert np.all(np.isfinite(Zn))
print("circuit OK")

# 3. data parsing -----------------------------------------------------------
txt = """# comment
freq(Hz), Zre, Zim
1.0, 10, -5
10.0, 8, -3
100.0, 6, -1
"""
d = parse_impedance_text(txt)
assert d.frequency.shape == (3,)
assert approx(d.Z, [10 - 5j, 8 - 3j, 6 - 1j])

# modulus / phase (deg)
txt2 = "f, |Z|, phase_deg\n1, 10, 0\n2, 5, -90\n"
d2 = parse_impedance_text(txt2)
assert approx(d2.Z, [10 + 0j, 5 * np.exp(-1j * np.pi / 2)], tol=1e-6)

# whitespace delimited, no header, 3 cols
d3 = parse_impedance_text("1 10 -5\n10 8 -3\n")
assert approx(d3.Z[0], 10 - 5j)
print("data OK")

# 4. fitting recovers known parameters --------------------------------------
true = {"R0": 20.0, "R1": 100.0, "Q1": 1e-5, "n1": 0.8, "W1": 150.0}
fq, Z = simulate("R0-Q1/R1-W1", true, seed=1, noise_pct=0.0)
res = fit_circuit("R0-Q1/R1-W1", fq, Z, weights="modulus")
assert res.success, res.message
for k, v in true.items():
    got = res.value(k)
    assert abs(got - v) / v < 1e-4, (k, got, v)
assert res.red_chi2 < 1e-8
assert res.std_errors[res.parameter_names.index("R1")] > 0
print("fitting OK  (red_chi2 = %.2e, nfev = %d)" % (res.red_chi2, res.nfev))

# fit with noise and wrong guess should still converge
fq, Z = simulate("R0-Q1/R1-W1", true, seed=3, noise_pct=0.5)
res2 = fit_circuit("R0-Q1/R1-W1", fq, Z, weights="modulus",
                   initial={"R0": 30, "R1": 80, "Q1": 2e-5, "n1": 0.7, "W1": 100})
assert res2.success
assert abs(res2.value("R1") - 100) < 5
print("fitting noisy OK  R1=%.2f  R0=%.2f" % (res2.value("R1"), res2.value("R0")))

# fixed parameter
res3 = fit_circuit("R0-Q1/R1-W1", fq, Z, fixed=["n1"], weights="modulus",
                   initial={"R0": 20, "R1": 100, "Q1": 1e-5, "n1": 0.8, "W1": 150})
assert res3.fixed[res3.parameter_names.index("n1")]
assert abs(res3.value("n1") - 0.8) < 1e-12
print("fixed-param OK")

# 5. Kramers-Kronig ---------------------------------------------------------
fq, Z = simulate("R0-Q1/R1-W1", true, seed=2, noise_pct=0.0)
kk = kramers_kronig_test(fq, Z)
assert kk.passed and kk.rms < 0.1
# corrupted data (add offset to imag) should fail
Zc = Z + 1j * 30.0
kk2 = kramers_kronig_test(fq, Zc)
assert not kk2.passed
print("KK OK  (rms=%.4f %%, corrupted rms=%.2f %%)" % (kk.rms, kk2.rms))

# 6. DRT --------------------------------------------------------------------
fq, Z = simulate("R0-R1/C1-R2/C2",
                 {"R0": 10, "R1": 100, "C1": 1e-6, "R2": 500, "C2": 1e-4},
                 seed=0, noise_pct=0.0)
drt = compute_drt(fq, Z)
assert drt.gamma.shape == drt.tau.shape
assert drt.rms < 0.5, drt.rms
# expect two peaks near tau1 = R1*C1 = 1e-4, tau2 = R2*C2 = 5e-2
assert len(drt.peaks) >= 2, drt.peaks
print("DRT OK  (peaks=%d, rms=%.3f%%)" % (len(drt.peaks), drt.rms))

# 7. demo datasets ----------------------------------------------------------
demos = demo_datasets()
assert len(demos) == 4
for name, (fq, Z) in demos.items():
    assert fq.shape == Z.shape and np.all(np.isfinite(Z))
print("demo datasets OK")

# 8. error handling ---------------------------------------------------------
try:
    parse_circuit("R0-X1/C1")
    raise SystemExit("should have raised")
except CircuitError:
    pass
try:
    parse_circuit("R0-(R1/C1")
    raise SystemExit("should have raised for unbalanced parens")
except CircuitError:
    pass
print("error handling OK")

# 9. schematic layout + rendering ---------------------------------------------
from eis.schematic import layout_tree, draw_schematic
from eis.library import CIRCUIT_LIBRARY
from matplotlib.figure import Figure
for e in CIRCUIT_LIBRARY:
    t = parse_circuit(e["circuit"])
    w, h, prims = layout_tree(t)
    assert w > 0 and h > 0 and len(prims) > 0
fig = Figure()
ax = fig.add_subplot(111)
draw_schematic(ax, parse_circuit("R0-Q1/R1-W1"), values={"R0": 10, "Q1": 1e-5,
              "n1": 0.8, "R1": 100, "W1": 80})
print("schematic OK")

# 10. netlist reduction --------------------------------------------------------
from eis.netlist import reduce_series_parallel, NotSeriesParallel
assert reduce_series_parallel([("a", "b", "R1"), ("b", "c", "R2")],
                              ("a", "c")) == "R1-R2"
e = reduce_series_parallel([("a", "b", "R1"), ("a", "b", "C1")], ("a", "b"))
assert e in ("(R1/C1)", "(C1/R1)")
# Wheatstone bridge must be rejected
try:
    reduce_series_parallel([("a", "b", "R1"), ("a", "c", "R2"),
                            ("b", "c", "R3"), ("b", "d", "R4"),
                            ("c", "d", "R5")], ("a", "d"))
    raise SystemExit("bridge should have been rejected")
except NotSeriesParallel:
    pass
print("netlist OK")

# 11. auto model selection -----------------------------------------------------
from eis.autofit import auto_fit
fq, Z = simulate("R0-Q1/R1-W1",
                 {"R0": 20, "R1": 100, "Q1": 1e-5, "n1": 0.8, "W1": 150},
                 noise_pct=0.5, seed=5)
res = auto_fit(fq, Z, n_restarts=2)
assert res.best is not None and np.isfinite(res.best.aic)
# every model carries a matching percentage (0-100) and a colour grade
for m in res.models:
    assert 0.0 <= m.match_pct <= 100.0
    assert m.grade in ("green", "yellow", "red")
# the true Randles model must be well-matched (green) and near the top
randles = [m for m in res.models
           if m.name in ("Randles cell (CPE)", "Randles cell",
                         "R + (R/CPE) + Warburg")]
assert randles, "Randles model missing from library"
assert max(m.match_pct for m in randles) >= 80.0, \
    [(m.name, m.match_pct) for m in randles]
assert res.models[0].rank == 1
print("auto model selection OK  (best = %s, match %.1f%%)"
      % (res.best.name, res.best.match_pct))

# 12. equivalent capacitance ---------------------------------------------------
from eis.elements import equivalent_capacitance
c = equivalent_capacitance(1e-5, 0.8, 100.0)
assert c is not None and 1e-7 < c < 1e-4
assert equivalent_capacitance(0.0, 0.8, 100.0) is None
print("equivalent capacitance OK")

# 13. preprocessing (outlier removal / correction) -----------------------------
from eis.preprocessing import find_outliers, remove_outliers, correct_outliers, clean_spectrum
fq, Z = simulate("R0-Q1/R1-W1",
                 {"R0": 20, "R1": 100, "Q1": 1e-5, "n1": 0.8, "W1": 150},
                 noise_pct=0.5, seed=11)
rng = np.random.default_rng(9)
Zb = Z.copy()
for i in (12, 40, 55):
    Zb[i] = Zb[i] * (1 + rng.uniform(0.6, 1.5)) + 1j * rng.uniform(-300, 300)
mask = find_outliers(fq, Zb)
det = list(np.where(mask)[0])
assert all(i in det for i in (12, 40, 55))
assert len(det) <= 5, det
# clean data -> no outliers
assert find_outliers(fq, Z).sum() == 0
fr, zr, nr = remove_outliers(fq, Zb)
assert len(fr) == len(fq) - len(det)
fc, zc, nc = correct_outliers(fq, Zb)
assert len(fc) == len(fq) and nc == len(det)
f0, z0, n0, _ = clean_spectrum(fq, Zb, "default")
assert n0 == 0 and len(f0) == len(fq)
print("preprocessing OK  (removed %d, corrected %d)" % (nr, nc))

# 14. KK threshold / verdict field ---------------------------------------------
kk = kramers_kronig_test(fq, Z)
assert hasattr(kk, "threshold") and kk.threshold > 0
assert any("VALID" in l or "INVALID" in l for l in kk.summary_lines())
print("KK verdict OK")

# 15. DRT frequency axis -------------------------------------------------------
drt = compute_drt(fq, Z)
assert drt.frequency.shape == drt.tau.shape
assert np.allclose(drt.frequency, 1.0 / (2.0 * np.pi * drt.tau))
print("DRT frequency OK")

# 16. report export formats (Word / PDF / Excel) ------------------------------
try:
    from eis.report import write_docx_report, write_pdf_report, write_excel
    import tempfile, os
    fit = fit_circuit("R0-Q1/R1-W1", fq, Z)
    secs = [{"heading": "Fit", "lines": fit.summary_lines()}]
    d = tempfile.mkdtemp()
    p1 = os.path.join(d, "t.docx"); write_docx_report(p1, "T", secs)
    p2 = os.path.join(d, "t.pdf"); write_pdf_report(p2, "T", secs)
    p3 = os.path.join(d, "t.xlsx")
    write_excel(p3, frequency=fq, Z=Z, fit=fit, kk=kk, drt=drt)
    for p in (p1, p2, p3):
        assert os.path.getsize(p) > 500, p
    print("docx / pdf / excel export OK")
except ImportError:
    print("report export formats skipped (optional deps missing)")

# 17. PyLib — Lin-KK (Schönleber), measurement model, KK integrals, readers ----
from eis.pylib import (lin_kk, measurement_model, kk_integral_relations,
                       calc_mu, get_tc_distribution, crop_frequencies,
                       ignore_below_x, rmse)

# calc_mu
assert abs(calc_mu([1, 2, 3]) - 1.0) < 1e-12
assert abs(calc_mu([1, -1, 1]) - 0.5) < 1e-12
# time-constant distribution
ts = get_tc_distribution(fq, 10)
assert ts[0] < ts[-1] and np.all(np.diff(np.log10(ts)) > 0)
# rmse
assert abs(rmse([0, 0], [3, 4]) - np.sqrt(12.5)) < 1e-12
# Lin-KK on compliant data
lk = lin_kk(fq, Z, c=0.85, max_M=50, fit_type="complex")
assert lk.M >= 1 and lk.residual_rms < 1.0 and lk.passed
# Lin-KK on corrupted data (imag offset)
lk2 = lin_kk(fq, Z + 1j * 50.0, c=0.85, max_M=50, fit_type="complex")
assert lk2.residual_rms > 1.0 and not lk2.passed
# measurement model
mm = measurement_model(fq, Z)
assert mm.residual_rms < 1.0
# KK integral relations (finite for RC data)
fq_rc, Z_rc = simulate("R0-R1/C1", {"R0": 10, "R1": 100, "C1": 1e-6},
                        noise_pct=0.1, seed=1)
w, Zpk, Zppk, Zpd, Zppd = kk_integral_relations(fq_rc, Z_rc)
assert np.all(np.isfinite(Zpk)) and np.all(np.isfinite(Zppk))
# preprocessing from the PDF
f2, z2 = ignore_below_x(fq, Z)
assert np.all(z2.imag < 0)
f3, z3 = crop_frequencies(fq, Z, freqmin=1.0, freqmax=1e3)
assert f3.min() >= 1.0 and f3.max() <= 1e3
print("PyLib (Lin-KK / measurement model / KK integrals / preprocessing) OK")

# 18. new circuit elements (La, Gs, T) -----------------------------------------
from eis.circuit import Circuit
for sym in ("Gs", "La", "T"):
    c = Circuit("R0-%s1" % sym)
    z = c.evaluate(c.defaults(), 2 * np.pi * np.logspace(-2, 5, 50))
    assert np.all(np.isfinite(z))
print("new elements (Gs, La, T) OK")

print("\nALL CORE TESTS PASSED")
