"""
Impedance data input / output and automatic column detection.

Supported formats
-----------------
* Generic delimited text (CSV, TSV, whitespace, semicolon).
* Comment lines beginning with ``#`` or ``;`` are skipped.
* A header row (non-numeric) is detected automatically.
* Columns may hold **frequency** together with either
    - ``Z'`` (real) and ``Z''`` (imaginary), or
    - ``|Z|`` (modulus) and ``phase`` (degrees or radians).
* Column meaning is auto-detected from the header; otherwise it falls back to
  (freq, Z', Z'') for three numeric columns.

Data returned is always standardised to ``(frequency [Hz], Z complex)``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

__all__ = ["detect_columns", "parse_impedance_text", "load_impedance",
           "save_impedance", "ImpedanceData"]


@dataclass
class ImpedanceData:
    """Standardised impedance dataset."""
    frequency: np.ndarray          # Hz
    Z: np.ndarray                  # complex
    source: str = ""               # file name or description
    units: dict = field(default_factory=dict)   # e.g. {"freq": "Hz", "Z": "Ohm"}
    header: list = field(default_factory=list)

    @property
    def Zreal(self) -> np.ndarray:
        return self.Z.real

    @property
    def Zimag(self) -> np.ndarray:
        return self.Z.imag

    @property
    def modulus(self) -> np.ndarray:
        return np.abs(self.Z)

    @property
    def phase_deg(self) -> np.ndarray:
        return np.degrees(np.angle(self.Z))

    def as_arrays(self):
        return self.frequency, self.Zreal, self.Zimag


# --------------------------------------------------------------------------- #
# column detection                                                             #
# --------------------------------------------------------------------------- #

_COL_HINTS = {
    "freq": ["freq", "frequency", "f ", "hz", " f", "ω", "w "],
    "real": ["re", "real", "z'", "zr", "zre", "z-real", "resistance", "rs"],
    "imag": ["im", "imag", "z\"", "zi", "zim", "z-imag", "-z''", "reactance"],
    "mod": ["|z|", "z ", "mod", "modulus", "mag", "magnitude", "|z", "zmod"],
    "phase": ["phase", "angle", "theta", "θ", "phi", "φ", "ph"],
}


def _norm(s: str) -> str:
    return s.strip().lower().replace(" ", "")


def detect_columns(headers, ncols):
    """
    Return a dict describing column roles.

    Returns ``{"freq": i, "real": i, "imag": i}`` or
    ``{"freq": i, "mod": i, "phase": i, "phase_deg": bool}``, or ``{}`` if
    unknown.
    """
    roles = {}

    def match(hint, text):
        return any(h in text for h in hint)

    texts = [_norm(str(h)) for h in headers] if headers else [""] * ncols
    freq_col = None
    for i, t in enumerate(texts):
        if t in ("f", "freq", "hz", "frequency") or match(_COL_HINTS["freq"], t):
            freq_col = i
            break

    # try real / imag
    real_col = imag_col = None
    for i, t in enumerate(texts):
        if i == freq_col:
            continue
        if real_col is None and match(_COL_HINTS["real"], t):
            real_col = i
        elif imag_col is None and match(_COL_HINTS["imag"], t):
            imag_col = i
    if freq_col is not None and real_col is not None and imag_col is not None:
        return {"freq": freq_col, "real": real_col, "imag": imag_col}

    # try modulus / phase
    mod_col = phase_col = None
    for i, t in enumerate(texts):
        if i == freq_col:
            continue
        if mod_col is None and match(_COL_HINTS["mod"], t):
            mod_col = i
        elif phase_col is None and match(_COL_HINTS["phase"], t):
            phase_col = i
    if freq_col is not None and mod_col is not None and phase_col is not None:
        ph_txt = texts[phase_col]
        phase_deg = ("deg" in ph_txt) or ("°" in ph_txt) or ("degree" in ph_txt)
        return {"freq": freq_col, "mod": mod_col, "phase": phase_col,
                "phase_deg": phase_deg}
    return {}


# --------------------------------------------------------------------------- #
# text parsing                                                                 #
# --------------------------------------------------------------------------- #

def _delimiter(line: str) -> str:
    """Detect the most likely delimiter among ',', '\\t', ';', whitespace."""
    for d in [",", "\t", ";"]:
        if d in line:
            return d
    return None  # whitespace


def _split(line: str, delim):
    if delim is None:
        return line.split()
    return [s.strip() for s in line.split(delim)]


_NUM = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def _is_number(s: str) -> bool:
    return bool(_NUM.match(s.strip()))


def parse_impedance_text(text: str, column_map=None, phase_deg=None):
    """
    Parse impedance text into an :class:`ImpedanceData`.

    Parameters
    ----------
    text : str
        Raw file content.
    column_map : dict, optional
        Explicit column assignment e.g. ``{"freq":0, "real":1, "imag":2}`` or
        ``{"freq":0, "mod":1, "phase":2}``. Overrides auto-detection.
    phase_deg : bool, optional
        Whether the phase column is in degrees (only for mod/phase input).

    Returns
    -------
    ImpedanceData
    """
    lines = [ln.rstrip("\n") for ln in text.splitlines()]
    # drop comment lines
    lines = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith(("#", ";"))]
    if not lines:
        raise ValueError("No data found in input.")

    header = []
    # detect header: first line containing a non-numeric token
    first = _split(lines[0], _delimiter(lines[0]))
    if not all(_is_number(t) for t in first):
        header = first
        lines = lines[1:]
    if not lines:
        raise ValueError("No numeric data found in input.")

    delim = _delimiter(lines[0])
    rows = []
    ncols = None
    for ln in lines:
        parts = _split(ln, delim)
        if not parts:
            continue
        nums = [_NUM.match(p) for p in parts]
        if not all(nums):
            continue
        if ncols is None:
            ncols = len(parts)
        if len(parts) != ncols:
            continue
        rows.append([float(p) for p in parts])

    if not rows:
        raise ValueError("No numeric data rows could be parsed.")
    arr = np.asarray(rows, dtype=float)

    if column_map is None:
        column_map = detect_columns(header, arr.shape[1])

    if not column_map:
        # fallback: assume (freq, Z', Z'')
        if arr.shape[1] < 3:
            raise ValueError(
                "Cannot auto-detect columns for a "
                f"{arr.shape[1]}-column file. Please assign columns manually.")
        column_map = {"freq": 0, "real": 1, "imag": 2}

    freq = arr[:, column_map["freq"]]
    if "real" in column_map and "imag" in column_map:
        Z = arr[:, column_map["real"]] + 1j * arr[:, column_map["imag"]]
    elif "mod" in column_map and "phase" in column_map:
        mod = arr[:, column_map["mod"]]
        ph = arr[:, column_map["phase"]]
        deg = column_map.get("phase_deg", True) if phase_deg is None else phase_deg
        ph_rad = np.radians(ph) if deg else ph
        Z = mod * np.exp(1j * ph_rad)
    else:
        raise ValueError("Incomplete column assignment.")

    # sort by ascending frequency
    order = np.argsort(freq)
    freq = freq[order]
    Z = Z[order]

    if np.any(freq <= 0):
        raise ValueError("Frequencies must be positive (got values <= 0).")

    return ImpedanceData(frequency=freq, Z=Z, header=header)


def load_impedance(path: str, **kwargs) -> ImpedanceData:
    """Load an impedance file from disk. See :func:`parse_impedance_text`."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    data = parse_impedance_text(text, **kwargs)
    data.source = path
    return data


def save_impedance(data: ImpedanceData, path: str, delimiter: str = ",") -> None:
    """Save standardised data (freq, Z', Z'', |Z|, phase) to a text file."""
    header = ["frequency_Hz", "Zre", "Zim", "|Z|", "phase_deg"]
    rows = np.column_stack([
        data.frequency, data.Zreal, data.Zimag,
        data.modulus, data.phase_deg,
    ])
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(delimiter.join(header) + "\n")
        for r in rows:
            fh.write(delimiter.join(f"{v:.8e}" for v in r) + "\n")
