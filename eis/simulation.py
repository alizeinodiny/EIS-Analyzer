"""
Synthetic impedance data generation and built-in demo datasets.
"""

from __future__ import annotations

import numpy as np

from .circuit import evaluate_circuit

__all__ = ["simulate", "demo_datasets", "DEMO_DATASETS"]


def simulate(circuit_text, params, freq_min=1e-3, freq_max=1e6,
             points_per_decade=10, noise_pct=0.0, seed=None):
    """
    Generate synthetic impedance data for a circuit.

    Parameters
    ----------
    circuit_text, params : str, dict
        Circuit and parameter values.
    freq_min, freq_max : float
        Frequency range in Hz.
    points_per_decade : int
        Logarithmic sampling density.
    noise_pct : float
        Gaussian noise on the modulus, in percent (0 = noiseless).
    seed : int, optional
        RNG seed for reproducible noise.

    Returns
    -------
    (frequency, Z) : tuple of ndarray
    """
    decades = np.log10(freq_max / freq_min)
    n = max(int(round(decades * points_per_decade)) + 1, 5)
    freq = np.logspace(np.log10(freq_min), np.log10(freq_max), n)
    omega = 2.0 * np.pi * freq
    Z = evaluate_circuit(circuit_text, params, omega)

    if noise_pct > 0:
        rng = np.random.default_rng(seed)
        rel = noise_pct / 100.0
        Zr = Z.real * (1 + rng.normal(0, rel, n)) + \
            rng.normal(0, rel * np.abs(Z), n)
        Zi = Z.imag * (1 + rng.normal(0, rel, n)) + \
            rng.normal(0, rel * np.abs(Z), n)
        Z = Zr + 1j * Zi
    return freq, Z


DEMO_DATASETS = {
    "Randles cell (R + Q/R + W)": {
        "circuit": "R0-Q1/R1-W1",
        "params": {"R0": 20.0, "R1": 100.0, "Q1": 1e-5, "n1": 0.8, "W1": 150.0},
        "freq_min": 1e-3, "freq_max": 1e5, "noise": 0.5,
    },
    "Two RC time constants": {
        "circuit": "R0-R1/C1-R2/C2",
        "params": {"R0": 10.0, "R1": 100.0, "C1": 1e-6,
                   "R2": 500.0, "C2": 1e-4},
        "freq_min": 1e-1, "freq_max": 1e6, "noise": 0.3,
    },
    "Blocking electrode (R + Q)": {
        "circuit": "R0-Q1",
        "params": {"R0": 50.0, "Q1": 1e-6, "n1": 0.9},
        "freq_min": 1e-1, "freq_max": 1e5, "noise": 0.2,
    },
    "Gerischer (R + G)": {
        "circuit": "R0-G1",
        "params": {"R0": 15.0, "G1": 2e-3, "K1": 10.0},
        "freq_min": 1e-2, "freq_max": 1e5, "noise": 0.3,
    },
}


def demo_datasets():
    """Return a dict of demo dataset names -> (frequency, Z) arrays."""
    out = {}
    for name, spec in DEMO_DATASETS.items():
        freq, Z = simulate(spec["circuit"], spec["params"],
                           freq_min=spec["freq_min"], freq_max=spec["freq_max"],
                           noise_pct=spec["noise"], seed=42)
        out[name] = (freq, Z)
    return out
