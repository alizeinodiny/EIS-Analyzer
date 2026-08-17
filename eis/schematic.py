"""
Schematic rendering of equivalent circuits.

A circuit tree (see :mod:`eis.circuit`) is laid out on a 2-D canvas and drawn
with standard electrical symbols (zigzag resistor, capacitor plates, inductor
arcs) and labelled boxes for the distributed elements (CPE, Warburg,
Gerischer).  The layout engine is also used by the graphical circuit editor and
the circuit library picker.

Coordinate convention: x increases to the right, y increases downward
(matplotlib default).  Each sub-circuit has a left terminal on its left edge at
mid-height and a right terminal on its right edge at mid-height.
"""

from __future__ import annotations

import numpy as np
from matplotlib.patches import Arc, Rectangle

from .elements import ELEMENTS

__all__ = [
    "ELEM_W", "ELEM_H", "layout_tree", "draw_schematic",
    "draw_element_symbol", "terminal_points", "format_parameter",
]

ELEM_W = 46.0     # default symbol width
ELEM_H = 34.0     # default symbol height
GAP_X = 26.0      # horizontal gap between series elements
GAP_Y = 20.0      # vertical gap between parallel branches
RAIL = 22.0       # gap from rail to element in a parallel group

#: elements drawn as labelled boxes
_BOX_SYMBOLS = {"Q", "W", "Wo", "Ws", "G", "Gs", "La", "T"}


# --------------------------------------------------------------------------- #
# layout                                                                       #
# --------------------------------------------------------------------------- #


def _offset(prim, dx, dy):
    kind = prim[0]
    if kind == "element":
        _, sym, idx, cx, cy, w, h = prim
        return ("element", sym, idx, cx + dx, cy + dy, w, h)
    if kind == "wire":
        return ("wire", [(x + dx, y + dy) for (x, y) in prim[1]])
    if kind == "node":
        return ("node", prim[1] + dx, prim[2] + dy)
    raise ValueError(f"unknown primitive {kind!r}")


def layout_tree(tree):
    """
    Lay out a circuit tree.

    Returns ``(width, height, primitives)``.  Primitives are
    ``("element", sym, idx, cx, cy, w, h)``, ``("wire", [(x,y), ...])`` and
    ``("node", x, y)``, in absolute coordinates relative to the top-left of the
    circuit bounding box.  The left terminal is at ``(0, height/2)`` and the
    right terminal at ``(width, height/2)``.
    """
    kind = tree[0]

    if kind == "elem":
        sym, idx = tree[1], tree[2]
        w, h = ELEM_W, ELEM_H
        return w, h, [("element", sym, idx, w / 2, h / 2, w, h)]

    if kind == "series":
        children = tree[1]
        wl, hl, pl = [], [], []
        for c in children:
            w, h, p = layout_tree(c)
            wl.append(w), hl.append(h), pl.append(p)
        H = max(hl)
        W = sum(wl) + GAP_X * (len(children) - 1)
        prims = []
        x = 0.0
        for i, (w, h, p) in enumerate(zip(wl, hl, pl)):
            dy = (H - h) / 2.0
            for pr in p:
                prims.append(_offset(pr, x, dy))
            x += w
            if i < len(children) - 1:
                prims.append(("wire", [(x, H / 2), (x + GAP_X, H / 2)]))
                x += GAP_X
        return W, H, prims

    if kind == "parallel":
        children = tree[1]
        wl, hl, pl = [], [], []
        for c in children:
            w, h, p = layout_tree(c)
            wl.append(w), hl.append(h), pl.append(p)
        inner_w = max(wl)
        H = sum(hl) + GAP_Y * (len(children) - 1)
        W = 2 * RAIL + inner_w
        prims = [
            ("wire", [(0.0, 0.0), (0.0, H)]),
            ("wire", [(W, 0.0), (W, H)]),
        ]
        y = 0.0
        for w, h, p in zip(wl, hl, pl):
            cx = RAIL + (inner_w - w) / 2.0
            for pr in p:
                prims.append(_offset(pr, cx, y))
            yc = y + h / 2.0
            prims.append(("wire", [(0.0, yc), (cx, yc)]))
            prims.append(("wire", [(cx + w, yc), (W, yc)]))
            prims.append(("node", 0.0, yc))
            prims.append(("node", W, yc))
            y += h + GAP_Y
        return W, H, prims

    raise ValueError(f"unknown node kind {kind!r}")


# --------------------------------------------------------------------------- #
# drawing                                                                      #
# --------------------------------------------------------------------------- #


def terminal_points(cx, cy, w, h):
    """Left and right terminal coordinates of a symbol centred at (cx, cy)."""
    return (cx - w / 2.0, cy), (cx + w / 2.0, cy)


def draw_element_symbol(ax, sym, idx, cx, cy, w=ELEM_W, h=ELEM_H,
                        value_text=None, show_label=True, fontsize=8):
    """Draw a single element symbol centred at (cx, cy)."""
    x0, x1 = cx - w / 2.0, cx + w / 2.0
    color = "#1a1a1a"

    if sym == "R":
        n = 6
        xs = np.linspace(x0, x1, n)
        ys = np.where(np.arange(n) % 2 == 0, cy + h / 3.0, cy - h / 3.0)
        ax.plot(xs, ys, color=color, lw=1.4, solid_capstyle="round")

    elif sym == "C":
        d = w / 6.0
        for xp in (cx - d, cx + d):
            ax.plot([xp, xp], [cy - h / 3.0, cy + h / 3.0],
                    color=color, lw=1.8)

    elif sym == "L":
        r = w / 8.0
        for k in range(4):
            xc = x0 + r + 2.0 * r * k
            upper = (k % 2 == 0)
            arc = Arc((xc, cy), 2 * r, 2 * r, angle=0.0,
                      theta1=0.0 if upper else 180.0,
                      theta2=180.0 if upper else 360.0,
                      color=color, lw=1.4)
            ax.add_patch(arc)

    elif sym in _BOX_SYMBOLS:
        ax.add_patch(Rectangle((x0, cy - h / 2.0), w, h, fill=False,
                               edgecolor=color, lw=1.3))
        label = {"Q": "Q", "W": "W", "Wo": "Wₒ", "Ws": "Wₛ",
                 "G": "G", "Gs": "Gₛ", "La": "Lₐ", "T": "T"}[sym]
        ax.text(cx, cy, f"{label}{idx}", ha="center", va="center",
                fontsize=fontsize)

    else:  # unknown element -> plain box
        ax.add_patch(Rectangle((x0, cy - h / 2.0), w, h, fill=False,
                               edgecolor=color, lw=1.3))
        ax.text(cx, cy, f"{sym}{idx}", ha="center", va="center",
                fontsize=fontsize)

    if show_label and sym not in _BOX_SYMBOLS:
        ax.text(cx, cy + h / 2.0 + 4.0, f"{sym}{idx}", ha="center",
                va="top", fontsize=fontsize)
    if value_text:
        yoff = h / 2.0 + 4.0 if (sym not in _BOX_SYMBOLS) else h / 2.0 + 14.0
        ax.text(cx, cy + yoff, value_text, ha="center", va="top",
                fontsize=fontsize - 1, color="#555555")


def format_parameter(sym, idx, values, units, digits=3):
    """Build a compact ``sym+idx = value unit`` label for a schematic."""
    meta = ELEMENTS[sym]
    names = [t + str(idx) for t in meta["params"]]
    parts = []
    for nm, unt in zip(names, meta["units"]):
        if nm in values:
            v = values[nm]
            try:
                s = f"{v:.{digits - 1}g}"
            except (TypeError, ValueError):
                s = str(v)
            parts.append(f"{s} {unt}")
    return ", ".join(parts)


def draw_schematic(ax, tree, values=None, units=None, title=None,
                   element_fontsize=8):
    """
    Render a circuit tree into ``ax``.

    Parameters
    ----------
    tree : tuple
        Parsed circuit tree.
    values : dict, optional
        Parameter values ``{name: value}`` used to annotate each element.
    units : dict, optional
        Parameter units (falls back to element defaults).
    title : str, optional
        Optional figure title.
    """
    w, h, prims = layout_tree(tree)
    margin = 12.0

    # draw wires first, then elements, then nodes
    for prim in prims:
        if prim[0] == "wire":
            xs = [p[0] for p in prim[1]]
            ys = [p[1] for p in prim[1]]
            ax.plot(xs, ys, color="#1a1a1a", lw=1.2)
    for prim in prims:
        if prim[0] == "element":
            _, sym, idx, cx, cy, ew, eh = prim
            vt = None
            if values is not None:
                vt = format_parameter(sym, idx, values, units)
            draw_element_symbol(ax, sym, idx, cx, cy, ew, eh,
                                value_text=vt, fontsize=element_fontsize)
    for prim in prims:
        if prim[0] == "node":
            ax.plot([prim[1]], [prim[2]], "o", ms=3.0, color="#1a1a1a")

    # left / right terminal stubs
    ax.plot([0.0, margin], [h / 2.0, h / 2.0], color="#1a1a1a", lw=1.2)
    ax.plot([w, w + margin], [h / 2.0, h / 2.0], color="#1a1a1a", lw=1.2)

    if title:
        ax.set_title(title, fontsize=10)

    ax.set_xlim(-margin, w + margin)
    ax.set_ylim(h + margin, -margin)   # invert so top is up
    ax.set_aspect("equal")
    ax.axis("off")
    return w, h
