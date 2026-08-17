"""
Equivalent-circuit representation: parsing and evaluation.

Circuit string syntax
---------------------
Series is written with ``-`` (or ``+``); parallel with ``/`` (or ``//``).
Parentheses ``( ... )`` group sub-circuits.  Elements are a letter symbol
followed by an optional index, e.g. ``R0-(R1/C1)-W1`` means a resistor R0 in
series with the parallel combination of R1 and C1, in series with a Warburg W1.

An omitted index is assigned automatically (first free index for that symbol).

Examples
--------
    ``R0-R1/C1``          Randles cell without Warburg
    ``R0-(Q1/R1)-W1``     Randles cell with CPE and Warburg
    ``R0-R1/C1-R2/C2``    two series RC time constants
    ``R0-(C1/(R1+W1))``   nested example
"""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from .elements import ELEMENTS, ELEMENT_ORDER, impedance_of_element

__all__ = ["Circuit", "parse_circuit", "evaluate_circuit", "CircuitError"]


class CircuitError(ValueError):
    """Raised when a circuit string cannot be parsed or evaluated."""


# --------------------------------------------------------------------------- #
# tokenizer                                                                    #
# --------------------------------------------------------------------------- #

_ELEM_START = re.compile(r"[A-Za-z]+")
_INDEX = re.compile(r"\d+")


def _tokenize(text: str):
    tokens = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
            continue
        if c in "-+/()":
            tokens.append(("op", c))
            i += 1
            continue
        m = _ELEM_START.match(text, i)
        if m:
            sym = m.group(0)
            i = m.end()
            m2 = _INDEX.match(text, i)
            idx = None
            if m2:
                idx = int(m2.group(0))
                i = m2.end()
            tokens.append(("elem", sym, idx))
            continue
        raise CircuitError(f"Unexpected character {c!r} in circuit string.")
    return tokens


# --------------------------------------------------------------------------- #
# parser (recursive descent)                                                   #
# --------------------------------------------------------------------------- #

def parse_circuit(text: str):
    """
    Parse a circuit string into a tree.

    Tree node forms
    ---------------
    ``("elem", symbol, index)``, ``("series", [nodes])``, ``("parallel", [nodes])``.

    Returns
    -------
    tuple
    """
    if not text or not text.strip():
        raise CircuitError("Empty circuit string.")

    tokens = _tokenize(text)

    # assign auto indices for omitted ones
    assigned = []
    counters = defaultdict(int)
    for tok in tokens:
        if tok[0] == "elem":
            sym, idx = tok[1], tok[2]
            if idx is None:
                idx = counters[sym]
                counters[sym] += 1
            else:
                counters[sym] = max(counters[sym], idx + 1)
            assigned.append(("elem", sym, idx))
        else:
            assigned.append(tok)

    tokens = assigned
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def parse_series():
        nodes = [parse_parallel()]
        while True:
            t = peek()
            if t and t[0] == "op" and t[1] in "-+":
                nonlocal_pos_advance()
                nodes.append(parse_parallel())
            else:
                break
        return ("series", nodes) if len(nodes) > 1 else nodes[0]

    def parse_parallel():
        nodes = [parse_atom()]
        while True:
            t = peek()
            if t and t[0] == "op" and t[1] == "/":
                nonlocal_pos_advance()
                nodes.append(parse_atom())
            else:
                break
        return ("parallel", nodes) if len(nodes) > 1 else nodes[0]

    def parse_atom():
        t = peek()
        if t is None:
            raise CircuitError("Unexpected end of circuit string.")
        if t[0] == "op" and t[1] == "(":
            nonlocal_pos_advance()
            node = parse_series()
            t2 = peek()
            if t2 and t2[0] == "op" and t2[1] == ")":
                nonlocal_pos_advance()
            else:
                raise CircuitError("Unbalanced parentheses in circuit string.")
            return node
        if t[0] == "elem":
            nonlocal_pos_advance()
            sym, idx = t[1], t[2]
            if sym not in ELEMENTS:
                raise CircuitError(
                    f"Unknown element {sym!r}. Available: {', '.join(ELEMENT_ORDER)}")
            return ("elem", sym, idx)
        raise CircuitError(f"Unexpected token {t!r} in circuit string.")

    def nonlocal_pos_advance():
        nonlocal pos
        pos += 1

    tree = parse_series()
    if pos != len(tokens):
        raise CircuitError("Unexpected trailing tokens in circuit string.")
    return tree


# --------------------------------------------------------------------------- #
# evaluation                                                                   #
# --------------------------------------------------------------------------- #

def evaluate_tree(tree, params: dict, omega):
    """Evaluate a parsed tree given a parameter dictionary (name -> value)."""
    kind = tree[0]
    if kind == "elem":
        sym, idx = tree[1], tree[2]
        names = [t + str(idx) for t in ELEMENTS[sym]["params"]]
        values = [params[nm] for nm in names]
        return impedance_of_element(sym, values, omega)
    if kind == "series":
        z = evaluate_tree(tree[1][0], params, omega)
        for node in tree[1][1:]:
            z = z + evaluate_tree(node, params, omega)
        return z
    if kind == "parallel":
        inv = 1.0 / evaluate_tree(tree[1][0], params, omega)
        for node in tree[1][1:]:
            inv = inv + 1.0 / evaluate_tree(node, params, omega)
        return 1.0 / inv
    raise CircuitError(f"Unknown node kind {kind!r}")


def evaluate_circuit(circuit_text: str, params: dict, omega):
    """Parse ``circuit_text`` and evaluate its impedance at ``omega``."""
    tree = parse_circuit(circuit_text)
    return evaluate_tree(tree, params, omega)


# --------------------------------------------------------------------------- #
# Circuit helper class                                                         #
# --------------------------------------------------------------------------- #

class Circuit:
    """A parsed circuit with convenient parameter metadata helpers."""

    def __init__(self, text: str):
        self.text = text.strip()
        self.tree = parse_circuit(self.text)
        self._params = self._collect()

    # -- parameter metadata -------------------------------------------------- #
    def _collect(self):
        params = []  # list of dict(name, template, units, default, bounds, symbol, index)
        seen = set()

        def walk(node):
            kind = node[0]
            if kind == "elem":
                sym, idx = node[1], node[2]
                meta = ELEMENTS[sym]
                for tmpl, unit, default, bnd in zip(
                        meta["params"], meta["units"], meta["defaults"], meta["bounds"]):
                    name = tmpl + str(idx)
                    if name in seen:
                        raise CircuitError(
                            f"Duplicate parameter name {name!r} in circuit.")
                    seen.add(name)
                    params.append({
                        "name": name, "template": tmpl, "units": unit,
                        "default": default, "bounds": bnd,
                        "symbol": sym, "index": idx,
                    })
            elif kind in ("series", "parallel"):
                for child in node[1]:
                    walk(child)

        walk(self.tree)
        return params

    # -- public API ---------------------------------------------------------- #
    @property
    def parameter_names(self) -> list:
        return [p["name"] for p in self._params]

    @property
    def n_params(self) -> int:
        return len(self._params)

    def defaults(self) -> dict:
        return {p["name"]: p["default"] for p in self._params}

    def bounds(self) -> dict:
        return {p["name"]: p["bounds"] for p in self._params}

    def units(self) -> dict:
        return {p["name"]: p["units"] for p in self._params}

    def metadata(self) -> list:
        return list(self._params)

    def evaluate(self, params: dict, omega):
        return evaluate_tree(self.tree, params, omega)

    def __repr__(self):
        return f"Circuit({self.text!r})"
