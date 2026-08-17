"""
Series-parallel reduction of a two-terminal element network to a circuit
string.  Used by the graphical circuit editor to convert a hand-drawn netlist
into an equivalent-circuit expression understood by the fitting engine.

Only series-parallel (non-bridged) networks can be expressed as a series/parallel
circuit string; a :class:`NotSeriesParallel` error is raised otherwise.
"""

from __future__ import annotations

__all__ = ["reduce_series_parallel", "NotSeriesParallel"]


class NotSeriesParallel(ValueError):
    """Raised when a network is not reducible to a series-parallel form."""


def reduce_series_parallel(edges, terminals):
    """
    Reduce a two-terminal element network to a circuit string.

    Parameters
    ----------
    edges : list of (node_a, node_b, expression)
        Each element connects two nodes and carries an expression string
        (e.g. ``"R1"``).
    terminals : (t_in, t_out)
        The two external terminal node ids.

    Returns
    -------
    str
        Circuit string using ``-`` for series and ``/`` for parallel.

    Raises
    ------
    NotSeriesParallel
        If the network cannot be reduced (e.g. a bridge topology).
    """
    # work on mutable list of [a, b, expr]
    edges = [[a, b, expr] for (a, b, expr) in edges]

    def _merge_parallel():
        groups = {}
        for i, (a, b, _e) in enumerate(edges):
            key = (a, b) if a <= b else (b, a)
            groups.setdefault(key, []).append(i)
        changed = False
        for key, idxs in groups.items():
            if len(idxs) < 2:
                continue
            a, b = key
            exprs = [edges[i][2] for i in idxs]
            # keep the element with the smallest name first for readability
            exprs.sort()
            new_expr = "(" + "/".join(exprs) + ")"
            # remove the old edges and insert the merged one
            for i in sorted(idxs, reverse=True):
                edges.pop(i)
            edges.append([a, b, new_expr])
            changed = True
        return changed

    def _merge_series():
        # node -> list of edge indices incident to it
        node_edges = {}
        for i, (a, b, _e) in enumerate(edges):
            node_edges.setdefault(a, []).append(i)
            node_edges.setdefault(b, []).append(i)
        changed = False
        for node, idxs in node_edges.items():
            if node in terminals:
                continue
            if len(idxs) == 2:
                i1, i2 = idxs
                a1, b1, e1 = edges[i1]
                a2, b2, e2 = edges[i2]
                # endpoints other than `node`
                p = a1 if b1 == node else b1
                q = a2 if b2 == node else b2
                if p == q:
                    continue  # self-loop; leave to parallel pass
                expr = e1 + "-" + e2
                # remove the two edges
                for i in sorted((i1, i2), reverse=True):
                    edges.pop(i)
                edges.append([p, q, expr])
                changed = True
                break
        return changed

    # iteratively reduce
    guard = 0
    while True:
        guard += 1
        if guard > 10000:
            raise NotSeriesParallel("reduction did not converge")
        a = _merge_parallel()
        b = _merge_series()
        if not a and not b:
            break
        if len(edges) == 1:
            break

    if len(edges) == 1:
        e = edges[0]
        if {e[0], e[1]} != set(terminals):
            raise NotSeriesParallel(
                "network does not terminate at the selected nodes")
        return e[2]

    raise NotSeriesParallel(
        "network is not series-parallel (a bridge topology cannot be "
        "expressed as series/parallel elements)")
