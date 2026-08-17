"""
A library of named equivalent circuits.

Each entry provides a human-readable name, a circuit string, and optional
parameter defaults / bounds.  The library is exposed to the GUI (for the
schematic picker) and to the automatic model-selection routine (as the pool of
candidate models).

The catalogue spans the classic electrochemical circuit families — pure
resistors/capacitors, single and multiple (R||C / R||CPE) time constants,
Warburg (semi-infinite and finite-length) diffusion, Gerischer chemical
elements, inductive artefacts, painted-coating and nested models, and
battery / porous-electrode models — giving the automatic model selector a wide
pool of physically-motivated candidates to fit against the data.

``KEY`` and ``SECONDARY`` map primary parameters to derived quantities
(capacitance from CPE, relaxation time, etc.) for nicer reporting.
"""

from __future__ import annotations

__all__ = ["CIRCUIT_LIBRARY", "LIBRARY_CATEGORIES", "library_entry"]

# derived-quantity helpers -------------------------------------------------- #
KEY = {
    "n1": "Q1", "n2": "Q2", "n3": "Q3", "n4": "Q4",
    "tau_o1": "Wo1", "tau_o2": "Wo2",
    "tau_s1": "Ws1", "tau_s2": "Ws2",
    "K1": "G1", "K2": "G2",
}


def _C_eff(params, q, n, R):
    """Effective capacitance of a CPE, C_eff = (Q*R)^(1/n)/R  (Brug et al.)."""
    try:
        Q = params[q]
        nn = params[n]
        RR = params[R]
        if Q > 0 and RR > 0 and 0 < nn < 1:
            return (Q * RR) ** (1.0 / nn) / RR
    except KeyError:
        pass
    return None


def _tau_RC(params, R, C):
    try:
        return params[R] * params[C]
    except KeyError:
        return None


# --------------------------------------------------------------------------- #
# parameter-dictionary helpers (keep the entries compact and consistent)       #
# --------------------------------------------------------------------------- #

def _R(i, v=100.0):
    return {f"R{i}": float(v)}


def _C(i, v=1e-5):
    return {f"C{i}": float(v)}


def _L(i, v=1e-5):
    return {f"L{i}": float(v)}


def _Q(i, v=1e-5, n=0.85):
    return {f"Q{i}": float(v), f"n{i}": float(n)}


def _W(i, v=100.0):
    return {f"W{i}": float(v)}


def _Wo(i, v=80.0, t=0.5):
    return {f"Wo{i}": float(v), f"tau_o{i}": float(t)}


def _Ws(i, v=80.0, t=0.5):
    return {f"Ws{i}": float(v), f"tau_s{i}": float(t)}


def _G(i, v=2e-3, K=10.0):
    return {f"G{i}": float(v), f"K{i}": float(K)}


def _Gs(i, v=100.0, t=1.0, phi=1.0):
    return {f"RG{i}": float(v), f"tG{i}": float(t), f"phi{i}": float(phi)}


def _La(i, v=1e-3, a=1.0):
    return {f"La{i}": float(v), f"a{i}": float(a)}


def _T(i, d=1e-5, r1=1.0, r2=1.0, k=1.0, Kd=1e-9):
    return {f"d{i}": float(d), f"rho1{i}": float(r1),
            f"rho2{i}": float(r2), f"k{i}": float(k), f"Kd{i}": float(Kd)}


def _e(name, cat, circ, params, note=""):
    return {"name": name, "cat": cat, "circuit": circ,
            "params": params, "note": note}


def _build_library():
    """Assemble the full circuit catalogue."""
    L = []

    # ---- fundamentals ----------------------------------------------------- #
    L.append(_e("Series resistor", "Fundamental", "R0", _R(0),
                "Pure ohmic behaviour."))
    L.append(_e("Resistor + capacitor (RC)", "Fundamental", "R0-C1",
                {**_R(0, 10), **_C(1, 1e-6)},
                "Solution resistance in series with a blocking capacitor."))
    L.append(_e("RC in parallel", "Fundamental", "R0-R1/C1",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-6)},
                "A single semicircle (charge transfer + double layer)."))
    L.append(_e("Randles cell", "Fundamental", "R0-(C1/R1)-W1",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-5), **_W(1, 100)},
                "Classic Randles: Rs + (Cdl || Rct) + Warburg diffusion."))
    L.append(_e("Randles cell (CPE)", "Fundamental", "R0-Q1/R1-W1",
                {**_R(0, 10), **_R(1, 100), **_Q(1, 1e-5), **_W(1, 100)},
                "Randles with a CPE instead of a pure capacitor."))

    # ---- single time constant -------------------------------------------- #
    L.append(_e("R + (R/CPE)", "One time constant", "R0-R1/Q1",
                {**_R(0, 10), **_R(1, 100), **_Q(1, 1e-5)},
                "Depressed semicircle (CPE charge transfer)."))
    L.append(_e("R + (R/C) + C (blocking)", "One time constant",
                "R0-C1-R1/C2",
                {**_R(0, 10), **_C(1, 1e-7), **_R(1, 100), **_C(2, 1e-5)},
                "Blocking series capacitance + interfacial RC."))
    L.append(_e("R + (R/CPE) + C (blocking)", "One time constant",
                "R0-C1-R1/Q1",
                {**_R(0, 10), **_C(1, 1e-7), **_R(1, 100), **_Q(1, 1e-5)},
                "Blocking capacitance + interfacial R-CPE."))
    L.append(_e("R + C/R (series C parallel R)", "One time constant",
                "R0-C1/R1",
                {**_R(0, 10), **_C(1, 1e-6), **_R(1, 100)},
                "Capacitor and resistor in parallel (ideal electrode)."))
    L.append(_e("R + (R/C) + C + (R/C)", "One time constant",
                "R0-R1/C1-C2-R2/C3",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-5),
                 **_C(2, 1e-7), **_R(2, 1e4), **_C(3, 1e-6)},
                "Two RC blocks with an interposed capacitor."))
    L.append(_e("R + CPE (blocking electrode)", "One time constant",
                "R0-Q1",
                {**_R(0, 50), **_Q(1, 1e-6)},
                "Capacitive (blocking) behaviour, e.g. a coated electrode."))
    L.append(_e("R + Q + R/Q", "One time constant", "R0-Q1-R1/Q2",
                {**_R(0, 10), **_Q(1, 1e-7), **_R(1, 100), **_Q(2, 1e-5)},
                "Blocking CPE + interfacial R-CPE."))
    L.append(_e("R + (R/C) + C", "One time constant", "R0-R1/C1-C2",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-5), **_C(2, 1e-7)},
                "RC semicircle with a series blocking capacitor."))
    L.append(_e("R + (R/CPE) + C", "One time constant", "R0-R1/Q1-C2",
                {**_R(0, 10), **_R(1, 100), **_Q(1, 1e-5), **_C(2, 1e-7)},
                "R-CPE semicircle with a series blocking capacitor."))

    # ---- two time constants ---------------------------------------------- #
    L.append(_e("Two RC time constants", "Two time constants",
                "R0-R1/C1-R2/C2",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-6),
                 **_R(2, 500), **_C(2, 1e-4)},
                "Two semicircles (e.g. grain + grain boundary)."))
    L.append(_e("Two CPE time constants", "Two time constants",
                "R0-Q1/R1-Q2/R2",
                {**_R(0, 10), **_R(1, 100), **_Q(1, 1e-5),
                 **_R(2, 500), **_Q(2, 1e-4)},
                "Two depressed semicircles."))
    L.append(_e("Two time constants (RC + RQ)", "Two time constants",
                "R0-R1/C1-R2/Q2",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-6),
                 **_R(2, 500), **_Q(2, 1e-4)},
                "One ideal + one depressed semicircle."))
    L.append(_e("Two time constants (RQ + RC)", "Two time constants",
                "R0-R1/Q1-R2/C2",
                {**_R(0, 10), **_R(1, 100), **_Q(1, 1e-5),
                 **_R(2, 500), **_C(2, 1e-4)},
                "One depressed + one ideal semicircle."))
    L.append(_e("Two RC + blocking C", "Two time constants",
                "R0-R1/C1-R2/C2-C3",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-6),
                 **_R(2, 500), **_C(2, 1e-4), **_C(3, 1e-7)},
                "Two semicircles + series blocking capacitance."))
    L.append(_e("Two RQ + blocking C", "Two time constants",
                "R0-R1/Q1-R2/Q2-C3",
                {**_R(0, 10), **_R(1, 100), **_Q(1, 1e-5),
                 **_R(2, 500), **_Q(2, 1e-4), **_C(3, 1e-7)},
                "Two depressed semicircles + blocking capacitance."))
    L.append(_e("C||R + RC (nested)", "Two time constants",
                "R0-C1/R1-R2/C2",
                {**_R(0, 10), **_C(1, 1e-6), **_R(1, 100),
                 **_R(2, 500), **_C(2, 1e-4)},
                "Parallel C||R block followed by an RC block."))
    L.append(_e("RC + Q||R (nested)", "Two time constants",
                "R0-R1/C1-Q2/R2",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-6),
                 **_Q(2, 1e-4), **_R(2, 500)},
                "RC block + parallel R-CPE block."))
    L.append(_e("C||R + Q||R (nested)", "Two time constants",
                "R0-C1/R1-Q2/R2",
                {**_R(0, 10), **_C(1, 1e-6), **_R(1, 100),
                 **_Q(2, 1e-4), **_R(2, 500)},
                "Parallel C||R + parallel R-CPE."))
    L.append(_e("Two RC + Warburg", "Two time constants",
                "R0-R1/C1-R2/C2-W1",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-6),
                 **_R(2, 500), **_C(2, 1e-4), **_W(1, 80)},
                "Two semicircles + semi-infinite diffusion."))
    L.append(_e("Two RQ + Warburg", "Two time constants",
                "R0-R1/Q1-R2/Q2-W1",
                {**_R(0, 10), **_R(1, 100), **_Q(1, 1e-5),
                 **_R(2, 500), **_Q(2, 1e-4), **_W(1, 80)},
                "Two depressed semicircles + Warburg."))
    L.append(_e("Mixed two-TC + Warburg", "Two time constants",
                "R0-R1/C1-R2/Q2-W1",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-6),
                 **_R(2, 500), **_Q(2, 1e-4), **_W(1, 80)},
                "RC + RQ semicircles with a Warburg tail."))
    L.append(_e("Two RC + finite Warburg (open)", "Two time constants",
                "R0-R1/C1-R2/C2-Wo1",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-6),
                 **_R(2, 500), **_C(2, 1e-4), **_Wo(1, 80)},
                "Two semicircles + transmissive finite diffusion."))
    L.append(_e("Two RC + finite Warburg (short)", "Two time constants",
                "R0-R1/C1-R2/C2-Ws1",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-6),
                 **_R(2, 500), **_C(2, 1e-4), **_Ws(1, 80)},
                "Two semicircles + reflective finite diffusion."))
    L.append(_e("Two RC + inductance", "Two time constants",
                "R0-R1/C1-R2/C2-L1",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-6),
                 **_R(2, 500), **_C(2, 1e-4), **_L(1)},
                "Two semicircles with a high-frequency inductive tail."))

    # ---- three time constants -------------------------------------------- #
    L.append(_e("Three RC time constants", "Three time constants",
                "R0-R1/C1-R2/C2-R3/C3",
                {**_R(0, 5), **_R(1, 50), **_C(1, 1e-6), **_R(2, 200),
                 **_C(2, 1e-4), **_R(3, 1000), **_C(3, 1e-2)},
                "Three resolved relaxations."))
    L.append(_e("Three CPE time constants", "Three time constants",
                "R0-R1/Q1-R2/Q2-R3/Q3",
                {**_R(0, 5), **_R(1, 50), **_Q(1, 1e-5), **_R(2, 200),
                 **_Q(2, 1e-4), **_R(3, 1000), **_Q(3, 1e-2)},
                "Three depressed relaxations."))
    L.append(_e("Three time constants (mixed)", "Three time constants",
                "R0-R1/C1-R2/Q2-R3/C3",
                {**_R(0, 5), **_R(1, 50), **_C(1, 1e-6), **_R(2, 200),
                 **_Q(2, 1e-4), **_R(3, 1000), **_C(3, 1e-2)},
                "Ideal / depressed / ideal triple semicircle."))
    L.append(_e("Three RC + Warburg", "Three time constants",
                "R0-R1/C1-R2/C2-R3/C3-W1",
                {**_R(0, 5), **_R(1, 50), **_C(1, 1e-6), **_R(2, 200),
                 **_C(2, 1e-4), **_R(3, 1000), **_C(3, 1e-2), **_W(1, 80)},
                "Three semicircles + Warburg diffusion."))
    L.append(_e("Three RQ + Warburg", "Three time constants",
                "R0-R1/Q1-R2/Q2-R3/Q3-W1",
                {**_R(0, 5), **_R(1, 50), **_Q(1, 1e-5), **_R(2, 200),
                 **_Q(2, 1e-4), **_R(3, 1000), **_Q(3, 1e-2), **_W(1, 80)},
                "Three depressed semicircles + Warburg."))
    L.append(_e("Three TC + blocking C", "Three time constants",
                "R0-R1/C1-R2/C2-R3/C3-C4",
                {**_R(0, 5), **_R(1, 50), **_C(1, 1e-6), **_R(2, 200),
                 **_C(2, 1e-4), **_R(3, 1000), **_C(3, 1e-2), **_C(4, 1e-7)},
                "Three semicircles + series blocking capacitance."))
    L.append(_e("Three TC + inductance", "Three time constants",
                "R0-R1/C1-R2/C2-R3/C3-L1",
                {**_R(0, 5), **_R(1, 50), **_C(1, 1e-6), **_R(2, 200),
                 **_C(2, 1e-4), **_R(3, 1000), **_C(3, 1e-2), **_L(1)},
                "Three semicircles with an inductive tail."))

    # ---- four time constants --------------------------------------------- #
    L.append(_e("Four RC time constants", "Four time constants",
                "R0-R1/C1-R2/C2-R3/C3-R4/C4",
                {**_R(0, 5), **_R(1, 50), **_C(1, 1e-6), **_R(2, 200),
                 **_C(2, 1e-5), **_R(3, 800), **_C(3, 1e-4),
                 **_R(4, 2000), **_C(4, 1e-2)},
                "Four resolved relaxations."))
    L.append(_e("Four CPE time constants", "Four time constants",
                "R0-R1/Q1-R2/Q2-R3/Q3-R4/Q4",
                {**_R(0, 5), **_R(1, 50), **_Q(1, 1e-5), **_R(2, 200),
                 **_Q(2, 1e-5), **_R(3, 800), **_Q(3, 1e-4),
                 **_R(4, 2000), **_Q(4, 1e-2)},
                "Four depressed relaxations."))
    L.append(_e("Four time constants (mixed)", "Four time constants",
                "R0-R1/C1-R2/Q2-R3/C3-R4/Q4",
                {**_R(0, 5), **_R(1, 50), **_C(1, 1e-6), **_R(2, 200),
                 **_Q(2, 1e-5), **_R(3, 800), **_C(3, 1e-4),
                 **_R(4, 2000), **_Q(4, 1e-2)},
                "Alternating ideal and depressed semicircles."))
    L.append(_e("Four RC + Warburg", "Four time constants",
                "R0-R1/C1-R2/C2-R3/C3-R4/C4-W1",
                {**_R(0, 5), **_R(1, 50), **_C(1, 1e-6), **_R(2, 200),
                 **_C(2, 1e-5), **_R(3, 800), **_C(3, 1e-4),
                 **_R(4, 2000), **_C(4, 1e-2), **_W(1, 80)},
                "Four semicircles + Warburg."))

    # ---- diffusion (Warburg) --------------------------------------------- #
    L.append(_e("Randles with finite-length Warburg", "Diffusion",
                "R0-Q1/R1-Wo1",
                {**_R(0, 10), **_R(1, 100), **_Q(1, 1e-5), **_Wo(1, 80)},
                "Transmissive (open) finite diffusion."))
    L.append(_e("Randles with reflective Warburg", "Diffusion",
                "R0-Q1/R1-Ws1",
                {**_R(0, 10), **_R(1, 100), **_Q(1, 1e-5), **_Ws(1, 80)},
                "Reflective (short) finite diffusion."))
    L.append(_e("R + (R/C) + Warburg", "Diffusion", "R0-R1/C1-W1",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-5), **_W(1, 100)},
                "Charge-transfer semicircle + semi-infinite Warburg."))
    L.append(_e("R + (R/CPE) + Warburg", "Diffusion", "R0-R1/Q1-W1",
                {**_R(0, 10), **_R(1, 100), **_Q(1, 1e-5), **_W(1, 100)},
                "Depressed semicircle + semi-infinite Warburg."))
    L.append(_e("R + (C||R) + Warburg", "Diffusion", "R0-C1/R1-W1",
                {**_R(0, 10), **_C(1, 1e-5), **_R(1, 100), **_W(1, 100)},
                "Parallel C||R block + Warburg."))
    L.append(_e("R + (R/C) + finite Warburg (open)", "Diffusion",
                "R0-R1/C1-Wo1",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-5), **_Wo(1, 80)},
                "Semicircle + transmissive finite diffusion."))
    L.append(_e("R + (R/CPE) + finite Warburg (open)", "Diffusion",
                "R0-R1/Q1-Wo1",
                {**_R(0, 10), **_R(1, 100), **_Q(1, 1e-5), **_Wo(1, 80)},
                "Depressed semicircle + transmissive finite diffusion."))
    L.append(_e("R + (R/C) + finite Warburg (short)", "Diffusion",
                "R0-R1/C1-Ws1",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-5), **_Ws(1, 80)},
                "Semicircle + reflective finite diffusion."))
    L.append(_e("R + (R/CPE) + finite Warburg (short)", "Diffusion",
                "R0-R1/Q1-Ws1",
                {**_R(0, 10), **_R(1, 100), **_Q(1, 1e-5), **_Ws(1, 80)},
                "Depressed semicircle + reflective finite diffusion."))
    L.append(_e("R + (R/C) + W + C", "Diffusion", "R0-R1/C1-W1-C2",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-5), **_W(1, 100),
                 **_C(2, 1e-7)},
                "Semicircle + Warburg with a blocking capacitance."))
    L.append(_e("R + (R/C) + two Warburgs", "Diffusion",
                "R0-R1/C1-W1-W2",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-5), **_W(1, 100),
                 **_W(2, 40)},
                "Semicircle + two serial diffusion processes."))
    L.append(_e("Warburg + (R/C)", "Diffusion", "R0-W1-R1/C1",
                {**_R(0, 10), **_W(1, 100), **_R(1, 100), **_C(1, 1e-5)},
                "Diffusion preceding the charge-transfer block."))
    L.append(_e("R + (R/C) + Ws + W", "Diffusion",
                "R0-R1/C1-Ws1-W1",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-5), **_Ws(1, 80),
                 **_W(1, 60)},
                "Semicircle + finite and semi-infinite diffusion."))
    L.append(_e("R + (C||R) + finite Warburg (open)", "Diffusion",
                "R0-C1/R1-Wo1",
                {**_R(0, 10), **_C(1, 1e-5), **_R(1, 100), **_Wo(1, 80)},
                "C||R block + transmissive finite diffusion."))

    # ---- Gerischer -------------------------------------------------------- #
    L.append(_e("Gerischer element", "Gerischer", "R0-G1",
                {**_R(0, 10), **_G(1)},
                "Chemical reaction (e.g. SOFC cathode)."))
    L.append(_e("R + R/G (Gerischer with charge transfer)", "Gerischer",
                "R0-R1/G1",
                {**_R(0, 10), **_R(1, 100), **_G(1)},
                "Gerischer in parallel with a charge-transfer resistance."))
    L.append(_e("R + R/G + Warburg", "Gerischer", "R0-R1/G1-W1",
                {**_R(0, 10), **_R(1, 100), **_G(1), **_W(1, 80)},
                "Gerischer + charge transfer + diffusion."))
    L.append(_e("R + R/G + C", "Gerischer", "R0-R1/G1-C2",
                {**_R(0, 10), **_R(1, 100), **_G(1), **_C(2, 1e-6)},
                "Gerischer with a series capacitance."))
    L.append(_e("R + R/G + RC", "Gerischer", "R0-R1/G1-R2/C2",
                {**_R(0, 10), **_R(1, 100), **_G(1), **_R(2, 500),
                 **_C(2, 1e-4)},
                "Gerischer + an additional RC process."))
    L.append(_e("R + Q/R + G", "Gerischer", "R0-Q1/R1-G1",
                {**_R(0, 10), **_R(1, 100), **_Q(1, 1e-5), **_G(1)},
                "Depressed charge transfer + Gerischer."))
    L.append(_e("R + G + RC", "Gerischer", "R0-G1-R1/C1",
                {**_R(0, 10), **_G(1), **_R(1, 100), **_C(1, 1e-5)},
                "Gerischer element before the charge-transfer block."))
    L.append(_e("R + R/G + finite Warburg (open)", "Gerischer",
                "R0-R1/G1-Wo1",
                {**_R(0, 10), **_R(1, 100), **_G(1), **_Wo(1, 80)},
                "Gerischer + transmissive finite diffusion."))
    L.append(_e("Finite Gerischer element", "Gerischer", "R0-Gs1",
                {**_R(0, 10), **_Gs(1)},
                "Finite-length Gerischer (impedance.py Gs)."))
    L.append(_e("R + R/Gs (finite Gerischer + CT)", "Gerischer",
                "R0-R1/Gs1",
                {**_R(0, 10), **_R(1, 100), **_Gs(1)},
                "Finite Gerischer with charge transfer."))
    L.append(_e("R + R/Gs + Warburg", "Gerischer", "R0-R1/Gs1-W1",
                {**_R(0, 10), **_R(1, 100), **_Gs(1), **_W(1, 80)},
                "Finite Gerischer + charge transfer + diffusion."))
    L.append(_e("R + R/G + R/G (two Gerischers)", "Gerischer",
                "R0-R1/G1-R2/G2",
                {**_R(0, 10), **_R(1, 100), **_G(1), **_R(2, 500), **_G(2)},
                "Two serial Gerischer processes."))

    # ---- inductive -------------------------------------------------------- #
    L.append(_e("R + L (inductive tail)", "Inductive", "R0-L1-R1",
                {**_R(0, 5), **_L(1), **_R(1, 50)},
                "High-frequency inductive loop (cabling)."))
    L.append(_e("R + (R/C) + L", "Inductive", "R0-R1/C1-L1",
                {**_R(0, 5), **_R(1, 100), **_C(1, 1e-5), **_L(1)},
                "Semicircle with an inductive tail."))
    L.append(_e("R + L + (R/C)", "Inductive", "R0-L1-R1/C1",
                {**_R(0, 5), **_L(1), **_R(1, 100), **_C(1, 1e-5)},
                "Inductance before the charge-transfer block."))
    L.append(_e("R + (R/C) + L + R", "Inductive", "R0-R1/C1-L1-R2",
                {**_R(0, 5), **_R(1, 100), **_C(1, 1e-5), **_L(1),
                 **_R(2, 20)},
                "Semicircle + inductive loop + series resistance."))
    L.append(_e("R + L + (R/CPE)", "Inductive", "R0-L1-R1/Q1",
                {**_R(0, 5), **_L(1), **_R(1, 100), **_Q(1, 1e-5)},
                "Inductance before a depressed semicircle."))
    L.append(_e("R + (R/L) + C", "Inductive", "R0-R1/L1-C1",
                {**_R(0, 5), **_R(1, 50), **_L(1), **_C(1, 1e-5)},
                "Parallel R-L block with a series capacitance."))
    L.append(_e("R + (R/C) + (R/L)", "Inductive", "R0-R1/C1-L1/R2",
                {**_R(0, 5), **_R(1, 100), **_C(1, 1e-5), **_L(1),
                 **_R(2, 50)},
                "Semicircle + parallel R-L block (inductive loop)."))
    L.append(_e("R + L + (R/C) + Warburg", "Inductive",
                "R0-L1-R1/C1-W1",
                {**_R(0, 5), **_L(1), **_R(1, 100), **_C(1, 1e-5),
                 **_W(1, 80)},
                "Inductance + semicircle + diffusion."))
    L.append(_e("R + (R/CPE) + (R/L)", "Inductive",
                "R0-R1/Q1-L1/R2",
                {**_R(0, 5), **_R(1, 100), **_Q(1, 1e-5), **_L(1),
                 **_R(2, 50)},
                "Depressed semicircle + parallel R-L block."))
    L.append(_e("R + La (modified inductance)", "Inductive", "R0-La1-R1",
                {**_R(0, 5), **_La(1), **_R(1, 50)},
                "Modified (fractional) inductance in series."))
    L.append(_e("R + (R/C) + La", "Inductive", "R0-R1/C1-La1",
                {**_R(0, 5), **_R(1, 100), **_C(1, 1e-5), **_La(1)},
                "Semicircle with a modified-inductance tail."))
    L.append(_e("R + (R/La)", "Inductive", "R0-R1/La1",
                {**_R(0, 5), **_R(1, 50), **_La(1)},
                "Parallel R-modified-inductance block."))

    # ---- coatings (nested Q/R) ------------------------------------------- #
    L.append(_e("Painted coating model", "Coatings", "R0-Q1/R1-Q2",
                {**_R(0, 50), **_Q(1, 1e-8, 0.9), **_R(1, 1e5),
                 **_Q(2, 1e-6, 0.8)},
                "Coating CPE + interfacial CPE (porous coating)."))
    L.append(_e("Nested three-CPE coating", "Coatings",
                "R0-Q1/R1-Q2/R2",
                {**_R(0, 50), **_Q(1, 1e-8, 0.9), **_R(1, 1e5),
                 **_Q(2, 1e-6, 0.8), **_R(2, 1e4)},
                "Three-layer nested coating model."))
    L.append(_e("C||R coating + CPE", "Coatings", "R0-C1/R1-Q2",
                {**_R(0, 50), **_C(1, 1e-8), **_R(1, 1e5), **_Q(2, 1e-6)},
                "Capacitive coating + interfacial CPE."))
    L.append(_e("CPE coating + capacitor", "Coatings", "R0-Q1/R1-C2",
                {**_R(0, 50), **_Q(1, 1e-8, 0.9), **_R(1, 1e5), **_C(2, 1e-6)},
                "CPE coating + interfacial capacitor."))
    L.append(_e("Nested CPE + RC coating", "Coatings",
                "R0-Q1/R1-C2/R2",
                {**_R(0, 50), **_Q(1, 1e-8, 0.9), **_R(1, 1e5),
                 **_C(2, 1e-6), **_R(2, 1e4)},
                "CPE coating + interfacial RC."))
    L.append(_e("Two-capacitor coating", "Coatings", "R0-C1/R1-C2/R2",
                {**_R(0, 50), **_C(1, 1e-8), **_R(1, 1e5), **_C(2, 1e-6),
                 **_R(2, 1e4)},
                "Capacitive two-layer coating."))
    L.append(_e("Four-CPE nested coating", "Coatings",
                "R0-Q1/R1-Q2/R2-Q3/R3",
                {**_R(0, 50), **_Q(1, 1e-8, 0.9), **_R(1, 1e5),
                 **_Q(2, 1e-7, 0.85), **_R(2, 1e4), **_Q(3, 1e-6, 0.8),
                 **_R(3, 1e4)},
                "Four-layer nested coating model."))
    L.append(_e("C + Q + RC nested coating", "Coatings",
                "R0-C1/R1-Q2/R2-Q3",
                {**_R(0, 50), **_C(1, 1e-8), **_R(1, 1e5),
                 **_Q(2, 1e-7, 0.85), **_R(2, 1e4), **_Q(3, 1e-6, 0.8)},
                "Capacitor + nested CPE coating."))
    L.append(_e("CPE + C + RC nested coating", "Coatings",
                "R0-Q1/R1-C2/R2-C3",
                {**_R(0, 50), **_Q(1, 1e-8, 0.9), **_R(1, 1e5),
                 **_C(2, 1e-7), **_R(2, 1e4), **_C(3, 1e-6)},
                "CPE + nested RC coating."))
    L.append(_e("Two-CPE + RC nested coating", "Coatings",
                "R0-Q1/R1-Q2/R2-C3",
                {**_R(0, 50), **_Q(1, 1e-8, 0.9), **_R(1, 1e5),
                 **_Q(2, 1e-7, 0.85), **_R(2, 1e4), **_C(3, 1e-6)},
                "Two nested CPEs + interfacial RC."))
    L.append(_e("Painted coating + Warburg", "Coatings",
                "R0-Q1/R1-Q2-W1",
                {**_R(0, 50), **_Q(1, 1e-8, 0.9), **_R(1, 1e5),
                 **_Q(2, 1e-6, 0.8), **_W(1, 80)},
                "Coating model with a diffusion tail."))
    L.append(_e("Blocking electrode (R + Q) + R/Q", "Coatings",
                "R0-Q1-R2/Q2",
                {**_R(0, 50), **_Q(1, 1e-8, 0.9), **_R(2, 1e5),
                 **_Q(2, 1e-6, 0.8)},
                "Blocking CPE + interfacial R-CPE."))

    # ---- battery / porous ------------------------------------------------- #
    L.append(_e("Battery: R + R/Q + T (porous)", "Battery & porous",
                "R0-R1/Q1-T1",
                {**_R(0, 5), **_R(1, 50), **_Q(1, 1e-4), **_T(1)},
                "Interfacial R-CPE + porous-electrode (Paasch T)."))
    L.append(_e("Battery: R + R/C + T", "Battery & porous",
                "R0-R1/C1-T1",
                {**_R(0, 5), **_R(1, 50), **_C(1, 1e-4), **_T(1)},
                "Interfacial RC + porous electrode."))
    L.append(_e("Battery: R + R/Q + finite Gerischer", "Battery & porous",
                "R0-R1/Q1-Gs1",
                {**_R(0, 5), **_R(1, 50), **_Q(1, 1e-4), **_Gs(1)},
                "Interfacial R-CPE + finite Gerischer diffusion."))
    L.append(_e("Battery: R + R/C + finite Gerischer", "Battery & porous",
                "R0-R1/C1-Gs1",
                {**_R(0, 5), **_R(1, 50), **_C(1, 1e-4), **_Gs(1)},
                "Interfacial RC + finite Gerischer diffusion."))
    L.append(_e("Battery: two interfaces + finite Gerischer",
                "Battery & porous", "R0-R1/Q1-R2/Q2-Gs1",
                {**_R(0, 5), **_R(1, 50), **_Q(1, 1e-4), **_R(2, 200),
                 **_Q(2, 1e-3), **_Gs(1)},
                "Two interfacial R-CPEs + finite Gerischer."))
    L.append(_e("Battery: R/Q + Warburg + T", "Battery & porous",
                "R0-R1/Q1-W1-T1",
                {**_R(0, 5), **_R(1, 50), **_Q(1, 1e-4), **_W(1, 80),
                 **_T(1)},
                "R-CPE + Warburg + porous electrode."))
    L.append(_e("Battery: R/Q + modified inductance", "Battery & porous",
                "R0-R1/Q1-La1",
                {**_R(0, 5), **_R(1, 50), **_Q(1, 1e-4), **_La(1)},
                "Interfacial R-CPE + modified inductance."))
    L.append(_e("Li-ion cell: R/Q + R/Q + W", "Battery & porous",
                "R0-R1/Q1-R2/Q2-W1",
                {**_R(0, 5), **_R(1, 50), **_Q(1, 1e-4), **_R(2, 200),
                 **_Q(2, 1e-3), **_W(1, 80)},
                "SEI + charge transfer + solid diffusion (Li-ion)."))
    L.append(_e("Li-ion cell: R/Q + R/C + W", "Battery & porous",
                "R0-R1/Q1-R2/C2-W1",
                {**_R(0, 5), **_R(1, 50), **_Q(1, 1e-4), **_R(2, 200),
                 **_C(2, 1e-3), **_W(1, 80)},
                "SEI CPE + charge-transfer RC + diffusion."))
    L.append(_e("Li-ion cell: R/C + R/Q + W", "Battery & porous",
                "R0-R1/C1-R2/Q2-W1",
                {**_R(0, 5), **_R(1, 50), **_C(1, 1e-4), **_R(2, 200),
                 **_Q(2, 1e-3), **_W(1, 80)},
                "SEI RC + charge-transfer CPE + diffusion."))
    L.append(_e("Li-ion cell: R/Q + R/Q + finite W", "Battery & porous",
                "R0-R1/Q1-R2/Q2-Wo1",
                {**_R(0, 5), **_R(1, 50), **_Q(1, 1e-4), **_R(2, 200),
                 **_Q(2, 1e-3), **_Wo(1, 80)},
                "SEI + charge transfer + finite-length diffusion."))
    L.append(_e("Li-ion cell: L + R/Q + R/Q + W", "Battery & porous",
                "R0-L1-R1/Q1-R2/Q2-W1",
                {**_R(0, 5), **_L(1), **_R(1, 50), **_Q(1, 1e-4),
                 **_R(2, 200), **_Q(2, 1e-3), **_W(1, 80)},
                "Inductive loop + SEI + charge transfer + diffusion."))
    L.append(_e("Fuel cell: R + R/Q + G", "Battery & porous",
                "R0-R1/Q1-G1",
                {**_R(0, 5), **_R(1, 50), **_Q(1, 1e-4), **_G(1)},
                "Charge-transfer CPE + Gerischer (SOFC cathode)."))
    L.append(_e("Fuel cell: R + R/Q + R/G", "Battery & porous",
                "R0-R1/Q1-R2/G1",
                {**_R(0, 5), **_R(1, 50), **_Q(1, 1e-4), **_R(2, 200),
                 **_G(1)},
                "Charge-transfer CPE + Gerischer with resistance."))

    # ---- mixed / depressed (RC + RQ combinations) ------------------------- #
    L.append(_e("RC + RQ + RC (alternating)", "Mixed RC/RQ",
                "R0-R1/C1-R2/Q2-R3/C3",
                {**_R(0, 5), **_R(1, 50), **_C(1, 1e-6), **_R(2, 200),
                 **_Q(2, 1e-4), **_R(3, 1000), **_C(3, 1e-2)},
                "Ideal / depressed / ideal triple."))
    L.append(_e("RQ + RC + RQ (alternating)", "Mixed RC/RQ",
                "R0-R1/Q1-R2/C2-R3/Q3",
                {**_R(0, 5), **_R(1, 50), **_Q(1, 1e-5), **_R(2, 200),
                 **_C(2, 1e-4), **_R(3, 1000), **_Q(3, 1e-2)},
                "Depressed / ideal / depressed triple."))
    L.append(_e("RC + RQ + Warburg", "Mixed RC/RQ",
                "R0-R1/C1-R2/Q2-W1",
                {**_R(0, 5), **_R(1, 50), **_C(1, 1e-6), **_R(2, 200),
                 **_Q(2, 1e-4), **_W(1, 80)},
                "Ideal + depressed semicircle + Warburg."))
    L.append(_e("RQ + RC + Warburg", "Mixed RC/RQ",
                "R0-R1/Q1-R2/C2-W1",
                {**_R(0, 5), **_R(1, 50), **_Q(1, 1e-5), **_R(2, 200),
                 **_C(2, 1e-4), **_W(1, 80)},
                "Depressed + ideal semicircle + Warburg."))
    L.append(_e("Two RQ + blocking CPE", "Mixed RC/RQ",
                "R0-R1/Q1-R2/Q2-Q3",
                {**_R(0, 5), **_R(1, 50), **_Q(1, 1e-5), **_R(2, 200),
                 **_Q(2, 1e-4), **_Q(3, 1e-7, 0.9)},
                "Two depressed semicircles + blocking CPE."))
    L.append(_e("Two RC + blocking CPE", "Mixed RC/RQ",
                "R0-R1/C1-R2/C2-Q3",
                {**_R(0, 5), **_R(1, 50), **_C(1, 1e-6), **_R(2, 200),
                 **_C(2, 1e-4), **_Q(3, 1e-7, 0.9)},
                "Two semicircles + blocking CPE."))
    L.append(_e("RC + RQ + finite W (open)", "Mixed RC/RQ",
                "R0-R1/C1-R2/Q2-Wo1",
                {**_R(0, 5), **_R(1, 50), **_C(1, 1e-6), **_R(2, 200),
                 **_Q(2, 1e-4), **_Wo(1, 80)},
                "Ideal + depressed semicircle + finite diffusion."))
    L.append(_e("RC + RQ + finite W (short)", "Mixed RC/RQ",
                "R0-R1/C1-R2/Q2-Ws1",
                {**_R(0, 5), **_R(1, 50), **_C(1, 1e-6), **_R(2, 200),
                 **_Q(2, 1e-4), **_Ws(1, 80)},
                "Ideal + depressed semicircle + reflective diffusion."))

    # ---- solid electrolyte / grain boundary ------------------------------- #
    L.append(_e("Grain + grain boundary (RC + RC + C)", "Solid electrolyte",
                "R0-R1/C1-R2/C2-C3",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-9), **_R(2, 1e4),
                 **_C(2, 1e-6), **_C(3, 1e-7)},
                "Bulk + grain-boundary + blocking electrode."))
    L.append(_e("Grain + grain boundary (RQ + RQ + C)", "Solid electrolyte",
                "R0-R1/Q1-R2/Q2-C3",
                {**_R(0, 10), **_R(1, 100), **_Q(1, 1e-9), **_R(2, 1e4),
                 **_Q(2, 1e-6), **_C(3, 1e-7)},
                "Depressed bulk + grain-boundary + blocking electrode."))
    L.append(_e("Grain + grain boundary + Warburg", "Solid electrolyte",
                "R0-R1/C1-R2/C2-W1",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-9), **_R(2, 1e4),
                 **_C(2, 1e-6), **_W(1, 80)},
                "Bulk + grain-boundary + diffusion."))
    L.append(_e("Grain + GB + electrode (RC + RC + RC)", "Solid electrolyte",
                "R0-R1/C1-R2/C2-R3/C3",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-9), **_R(2, 1e4),
                 **_C(2, 1e-6), **_R(3, 500), **_C(3, 1e-5)},
                "Bulk + grain-boundary + electrode polarisation."))

    # ---- additional general-purpose combinations -------------------------- #
    L.append(_e("R + Q/R + Q/R (two nested CPEs)", "General",
                "R0-Q1/R1-Q2/R2",
                {**_R(0, 10), **_Q(1, 1e-6), **_R(1, 100), **_Q(2, 1e-4),
                 **_R(2, 500)},
                "Two nested parallel R-CPE blocks."))
    L.append(_e("R + (R/C) + (R/C) parallel", "General",
                "R0-(R1/C1)/(R2/C2)",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-6), **_R(2, 500),
                 **_C(2, 1e-4)},
                "Two RC blocks in parallel."))
    L.append(_e("R + C + (R/C)", "General", "R0-C1-(R1/C2)",
                {**_R(0, 10), **_C(1, 1e-7), **_R(1, 100), **_C(2, 1e-5)},
                "Series capacitance + parallel RC block."))
    L.append(_e("R + Q + (R/Q)", "General", "R0-Q1-(R1/Q2)",
                {**_R(0, 10), **_Q(1, 1e-7, 0.9), **_R(1, 100), **_Q(2, 1e-5)},
                "Series CPE + parallel R-CPE block."))
    L.append(_e("R + (R/C) + (R/Q)", "General", "R0-R1/C1-R2/Q2",
                {**_R(0, 10), **_R(1, 100), **_C(1, 1e-6), **_R(2, 500),
                 **_Q(2, 1e-4)},
                "Ideal RC followed by a depressed RC."))
    L.append(_e("R + (R/Q) + (R/C)", "General", "R0-R1/Q1-R2/C2",
                {**_R(0, 10), **_R(1, 100), **_Q(1, 1e-5), **_R(2, 500),
                 **_C(2, 1e-4)},
                "Depressed RC followed by an ideal RC."))

    return L


CIRCUIT_LIBRARY = _build_library()

#: category ordering for menus
LIBRARY_CATEGORIES = [
    "Fundamental", "One time constant", "Two time constants",
    "Three time constants", "Four time constants", "Diffusion", "Gerischer",
    "Inductive", "Coatings", "Battery & porous", "Mixed RC/RQ",
    "Solid electrolyte", "General",
]


def library_entry(name: str) -> dict:
    for e in CIRCUIT_LIBRARY:
        if e["name"] == name:
            return e
    raise KeyError(f"unknown circuit library entry {name!r}")
