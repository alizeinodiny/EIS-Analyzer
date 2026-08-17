"""Headless test for the Autoscale chart option."""

import numpy as np

from eis.simulation import simulate


def main():
    import main as m

    app = m.EISApp()
    fq, Z = simulate("R0-R1/C1-R2/C2",
                     {"R0": 10, "R1": 100, "C1": 1e-6, "R2": 500, "C2": 1e-4},
                     seed=0, noise_pct=0.0)
    app._set_data(fq, Z, "test")

    def get_limits():
        app.redraw()
        ax = app.figure.axes[0]
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        return x0, x1, y0, y1

    # ---- Autoscale ON (default): tight fit to data with a small margin ---- #
    app.plot_type.set("Nyquist")
    x0, x1, y0, y1 = get_limits()
    zr, zi = Z.real, -Z.imag
    data_x0, data_x1 = zr.min(), zr.max()
    data_y0, data_y1 = zi.min(), zi.max()
    # limits must contain the data and add only a small (~5%) margin
    assert x0 <= data_x0 and x1 >= data_x1, (x0, x1, data_x0, data_x1)
    assert y0 <= data_y0 and y1 >= data_y1
    x_margin = (x1 - x0 - (data_x1 - data_x0)) / (data_x1 - data_x0)
    y_margin = (y1 - y0 - (data_y1 - data_y0)) / (data_y1 - data_y0)
    assert 0.0 <= x_margin < 0.2, x_margin
    assert 0.0 <= y_margin < 0.2, y_margin
    print(f"  autoscale ON: x=[{x0:.2f},{x1:.2f}] y=[{y0:.2f},{y1:.2f}] "
          f"(margin x={x_margin:.2%}, y={y_margin:.2%}) OK")

    # ---- Bode also autoscales tightly ---- #
    app.plot_type.set("Bode")
    x0, x1, y0, y1 = get_limits()   # magnitude axes (log)
    assert x0 <= fq.min() and x1 >= fq.max()

    # ---- Autoscale OFF: equal aspect on Nyquist ---- #
    app.autoscale.set(False)
    app.plot_type.set("Nyquist")
    app.redraw()
    ax = app.figure.axes[0]
    aspect = ax.get_aspect()
    assert aspect == 1.0, aspect   # equal aspect, not 'auto'
    print(f"  autoscale OFF: equal-aspect Nyquist (aspect={aspect}) OK")

    # and with autoscale ON the Nyquist aspect is 'auto' (tight fit)
    app.autoscale.set(True)
    app.plot_type.set("Nyquist")
    app.redraw()
    ax = app.figure.axes[0]
    assert ax.get_aspect() == "auto", ax.get_aspect()
    print("  autoscale ON: Nyquist aspect is 'auto' (tight fit) OK")

    app.destroy()
    print("ALL AUTOSCALE TESTS PASSED")


if __name__ == "__main__":
    main()
