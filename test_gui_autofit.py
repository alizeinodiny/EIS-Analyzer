"""Headless GUI test for the expanded auto-fit (match % + colour grading)."""

import numpy as np
import warnings

from eis.simulation import simulate
from eis.autofit import auto_fit


def main():
    warnings.filterwarnings("ignore")
    import main as m

    app = m.EISApp()
    fq, Z = simulate("R0-Q1/R1-W1",
                     {"R0": 20, "R1": 100, "Q1": 1e-5, "n1": 0.8, "W1": 150},
                     noise_pct=0.5, seed=5)
    app._set_data(fq, Z, "test")

    # 1. run auto-fit synchronously (small pool to keep it fast)
    res = auto_fit(fq, Z, n_restarts=2, max_models=40)
    app._af_results = res
    app.autofit = res

    # 2. build the dialog and insert rows with colour tags
    app.open_autofit()
    app._af_results = res
    app.af_tree.delete(*app.af_tree.get_children())
    for model in res.models:
        sum_err = "" if not np.isfinite(model.param_err_sum) else \
            f"{model.param_err_sum:.3g}"
        app.af_tree.insert(
            "", "end",
            values=(model.rank, model.name, model.circuit,
                    f"{model.match_pct:.1f}", f"{model.rms:.3f}",
                    f"{model.aic:.4g}", f"{model.red_chi2:.4g}",
                    sum_err, model.note),
            tags=(model.grade,))
    rows = app.af_tree.get_children()
    assert len(rows) == 40, len(rows)
    # the "Match %" column (index 3) must be numeric and in [0,100]
    for r in rows:
        vals = app.af_tree.item(r)["values"]
        assert 0.0 <= float(vals[3]) <= 100.0, vals
        tags = app.af_tree.item(r)["tags"]
        assert tags and tags[0] in ("green", "yellow", "red"), tags
    print("  tree rows + match% + colour tags OK")

    # 3. exercise the details section on the best model
    best = res.best
    sel = rows[0]
    app.af_tree.selection_set(sel)
    app._af_on_select(None)
    detail = app.af_detail.get("1.0", "end")
    assert "Element errors" in detail or "match" in detail, detail
    assert f"{best.match_pct:.1f}" in detail
    print(f"  details section OK (best = {best.name}, "
          f"match {best.match_pct:.1f}%)")

    # 4. grade distribution sanity
    greens = [m for m in res.models if m.grade == "green"]
    assert any(m.name in ("Randles cell (CPE)", "Randles cell",
                          "R + (R/CPE) + Warburg") and m.grade == "green"
               for m in res.models)
    print(f"  grade distribution: {len(greens)} green / "
          f"{len([m for m in res.models if m.grade=='yellow'])} yellow / "
          f"{len([m for m in res.models if m.grade=='red'])} red")

    app.destroy()
    print("ALL AUTOFIT GUI TESTS PASSED")


if __name__ == "__main__":
    main()
