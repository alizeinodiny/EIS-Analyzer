"""
Impedance definitions of the equivalent-circuit elements.

Every element is described by:

* ``params``   : ordered parameter-name templates (a full name appends an index,
                 e.g. template ``Q`` with index ``2`` -> ``Q2``).
* ``units``    : display units for each parameter.
* ``defaults`` : sensible starting values.
* ``bounds``   : (low, high) fitting bounds; ``None`` means unbounded.
* ``func``     : ``func(values: tuple[float, ...], omega: array) -> complex array``

Conventions
-----------
* ``omega`` is the angular frequency ``2*pi*f`` (rad/s) and must be > 0.
* The semi-infinite Warburg coefficient ``W`` is defined by
  ``Z = W / sqrt(j*omega)``, so its real part is ``W / sqrt(2*omega)``.
* Finite-length Warburg elements use a diffusion time constant ``tau``:
      open (transmissive) : ``Z = W/sqrt(j w) * coth(sqrt(j w tau))``
      short (reflective)  : ``Z = W/sqrt(j w) * tanh(sqrt(j w tau))``
* The Gerischer element ``Z = 1 / (G * sqrt(K + j*omega))``.
"""

from __future__ import annotations

import numpy as np

__all__ = ["ELEMENTS", "ELEMENT_ORDER", "impedance_of_element"]


# --------------------------------------------------------------------------- #
# impedance functions — each takes (values: tuple, omega: 1-D array)           #
# --------------------------------------------------------------------------- #

def _z_R(values, omega):
    (R,) = values
    return np.full(np.shape(omega), complex(R, 0.0))


def _z_C(values, omega):
    (C,) = values
    return 1.0 / (1j * omega * C)


def _z_L(values, omega):
    (L,) = values
    return 1j * omega * L


def _z_Q(values, omega):
    Q, n = values
    return 1.0 / (Q * (1j * omega) ** n)


def _z_W(values, omega):
    (W,) = values
    return W / np.sqrt(1j * omega)


def _z_Wo(values, omega):
    W, tau = values
    u = np.sqrt(1j * omega * tau)
    return W / np.sqrt(1j * omega) * (1.0 / np.tanh(u))


def _z_Ws(values, omega):
    W, tau = values
    u = np.sqrt(1j * omega * tau)
    return W / np.sqrt(1j * omega) * np.tanh(u)


def _z_G(values, omega):
    G, K = values
    return 1.0 / (G * np.sqrt(K + 1j * omega))


def _z_La(values, omega):
    # modified inductance (impedance.py "La" element)
    L, alpha = values
    return L * (1j * omega) ** alpha


def _z_Gs(values, omega):
    # finite-length Gerischer (impedance.py "Gs" element)
    RG, tG, phi = values
    u = np.sqrt(1.0 + 1j * omega * tG)
    return RG * np.tanh(phi * u) / u


def _z_T(values, omega):
    # macrohomogeneous porous electrode (Paasch et al. 1993; impedance.py "T")
    d, rho1, rho2, k, Kd = values
    A = d * rho2 ** 2 / (rho1 + rho2)
    B = d * 2.0 * rho1 * rho2 / (rho1 + rho2)
    a = k * d ** 2 / Kd
    b = d ** 2 / Kd
    beta = np.sqrt(a + 1j * omega * b)
    return A * (1.0 / np.tanh(beta)) / beta + B / (beta * np.sinh(beta))


# --------------------------------------------------------------------------- #
# element registry                                                            #
# --------------------------------------------------------------------------- #

ELEMENTS = {
    "R": {
        "name": "Resistor",
        "params": ["R"],
        "units": ["Ω"],
        "defaults": [100.0],
        "bounds": [(0.0, None)],
        "func": _z_R,
    },
    "C": {
        "name": "Capacitor",
        "params": ["C"],
        "units": ["F"],
        "defaults": [1e-6],
        "bounds": [(0.0, None)],
        "func": _z_C,
    },
    "L": {
        "name": "Inductor",
        "params": ["L"],
        "units": ["H"],
        "defaults": [1e-3],
        "bounds": [(0.0, None)],
        "func": _z_L,
    },
    "Q": {
        "name": "Constant phase element",
        "params": ["Q", "n"],
        "units": ["S·sⁿ", "—"],
        "defaults": [1e-5, 0.8],
        "bounds": [(0.0, None), (0.0, 1.0)],
        "func": _z_Q,
    },
    "W": {
        "name": "Warburg (semi-infinite)",
        "params": ["W"],
        "units": ["Ω·s⁻⁰·⁵"],
        "defaults": [100.0],
        "bounds": [(0.0, None)],
        "func": _z_W,
    },
    "Wo": {
        "name": "Warburg finite (open)",
        "params": ["Wo", "tau_o"],
        "units": ["Ω·s⁻⁰·⁵", "s"],
        "defaults": [100.0, 0.1],
        "bounds": [(0.0, None), (0.0, None)],
        "func": _z_Wo,
    },
    "Ws": {
        "name": "Warburg finite (short)",
        "params": ["Ws", "tau_s"],
        "units": ["Ω·s⁻⁰·⁵", "s"],
        "defaults": [100.0, 0.1],
        "bounds": [(0.0, None), (0.0, None)],
        "func": _z_Ws,
    },
    "G": {
        "name": "Gerischer",
        "params": ["G", "K"],
        "units": ["S·s⁰·⁵", "s⁻¹"],
        "defaults": [1e-3, 1.0],
        "bounds": [(0.0, None), (0.0, None)],
        "func": _z_G,
    },
    "La": {
        "name": "Modified inductance",
        "params": ["La", "a"],
        "units": ["Ω·sᵃ", "—"],
        "defaults": [1e-3, 1.0],
        "bounds": [(0.0, None), (0.0, 1.0)],
        "func": _z_La,
    },
    "Gs": {
        "name": "Gerischer finite",
        "params": ["RG", "tG", "phi"],
        "units": ["Ω", "s", "—"],
        "defaults": [100.0, 1.0, 1.0],
        "bounds": [(0.0, None), (0.0, None), (0.0, None)],
        "func": _z_Gs,
    },
    "T": {
        "name": "Porous electrode (Paasch)",
        "params": ["d", "rho1", "rho2", "k", "Kd"],
        "units": ["m", "Ω·m", "Ω·m", "s⁻¹", "m²·s⁻¹"],
        "defaults": [1e-5, 1.0, 1.0, 1.0, 1e-9],
        "bounds": [(0.0, None)] * 5,
        "func": _z_T,
    },
}

#: stable display / parsing order for palettes and menus
ELEMENT_ORDER = ["R", "C", "L", "Q", "W", "Wo", "Ws", "G", "Gs", "La", "T"]


def impedance_of_element(symbol: str, values, omega):
    """
    Impedance of a single element.

    Parameters
    ----------
    symbol : str
        Element symbol (key of :data:`ELEMENTS`).
    values : sequence of float
        Parameter values in the order given by ``ELEMENTS[symbol]["params"]``.
    omega : array_like
        Angular frequency (rad/s).

    Returns
    -------
    complex ndarray
    """
    if symbol not in ELEMENTS:
        raise ValueError(f"Unknown element {symbol!r}. "
                         f"Available: {', '.join(ELEMENT_ORDER)}")
    omega = np.asarray(omega, dtype=float)
    vals = tuple(float(v) for v in values)
    return ELEMENTS[symbol]["func"](vals, omega)


def full_parameter_names(symbol: str, index: int) -> list:
    """Parameter names for one element instance (symbol + index)."""
    if symbol not in ELEMENTS:
        raise ValueError(f"Unknown element {symbol!r}")
    return [t + str(index) for t in ELEMENTS[symbol]["params"]]


def equivalent_capacitance(Q: float, n: float, R: float) -> float:
    """
    Effective capacitance of a CPE in parallel with a resistor (Brug et al.,
    J. Electroanal. Chem. 176 (1984) 275):

        C_eff = (Q * R)^(1/n) / R

    Returns ``None`` if the inputs are outside the valid range.
    """
    if not (Q > 0 and R > 0 and 0 < n < 1):
        return None
    return (Q * R) ** (1.0 / n) / R
