"""
Report and export utilities: CSV data tables, PNG plots, an HTML report,
Microsoft Word (.docx) and PDF reports, and an Excel (.xlsx) workbook with
embedded charts.

Optional dependencies
---------------------
* Word  : ``python-docx``
* Excel : ``openpyxl``
* PDF   : ``reportlab``

All are listed in ``requirements.txt``.
"""

from __future__ import annotations

import base64
import io

import numpy as np

__all__ = ["write_csv", "write_html_report", "write_docx_report",
           "write_pdf_report", "write_excel", "figure_to_png_base64",
           "figure_to_png_bytes", "format_value"]


def format_value(v, sig=4):
    """Format a number in scientific notation."""
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:.{sig-1}e}"


def write_csv(path, frequency, Z, Z_model=None):
    """Write frequency, data and (optionally) model to a CSV file."""
    cols = [frequency, Z.real, Z.imag, np.abs(Z), np.degrees(np.angle(Z))]
    header = ["frequency_Hz", "Zre_data", "Zim_data", "|Z|_data", "phase_deg"]
    if Z_model is not None:
        cols += [Z_model.real, Z_model.imag]
        header += ["Zre_model", "Zim_model"]
    arr = np.column_stack(cols)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(",".join(header) + "\n")
        for row in arr:
            fh.write(",".join(f"{v:.8e}" for v in row) + "\n")


def figure_to_png_bytes(fig, dpi=130):
    """Render a matplotlib figure to PNG bytes."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    return buf.getvalue()


def figure_to_png_base64(fig):
    """Render a matplotlib figure to a base64-encoded PNG string."""
    return base64.b64encode(figure_to_png_bytes(fig)).decode("ascii")


# --------------------------------------------------------------------------- #
# HTML                                                                         #
# --------------------------------------------------------------------------- #

def write_html_report(path, title, sections):
    """Write an HTML report (sections may contain lines / tables / figures)."""
    parts = []
    parts.append("<!DOCTYPE html><html><head><meta charset='utf-8'>")
    parts.append("<style>"
                 "body{font-family:Helvetica,Arial,sans-serif;margin:2em;color:#222;}"
                 "h1{color:#143c5a;border-bottom:2px solid #143c5a;padding-bottom:.2em;}"
                 "h2{color:#1d5f8a;margin-top:1.4em;}"
                 "table{border-collapse:collapse;margin:.6em 0;}"
                 "th,td{border:1px solid #bbb;padding:.35em .7em;text-align:left;"
                 "font-family:monospace;}"
                 "th{background:#eef4f8;}"
                 "pre{background:#f6f6f6;padding:.8em;border:1px solid #ddd;"
                 "border-radius:4px;overflow-x:auto;}"
                 "img{max-width:640px;border:1px solid #ddd;margin:.5em 0;}"
                 ".ok{color:#0a7d33;font-weight:bold;}"
                 ".bad{color:#c0392b;font-weight:bold;}"
                 "</style></head><body>")
    parts.append(f"<h1>{_escape(title)}</h1>")

    for s in sections:
        if s.get("heading"):
            parts.append(f"<h2>{_escape(s['heading'])}</h2>")
        if s.get("text"):
            parts.append(f"<p>{_escape(s['text'])}</p>")
        if s.get("lines"):
            parts.append("<pre>" + _escape("\n".join(s["lines"])) + "</pre>")
        if s.get("table"):
            t = s["table"]
            parts.append("<table><tr>" +
                         "".join(f"<th>{_escape(h)}</th>" for h in t["header"]) +
                         "</tr>")
            for row in t["rows"]:
                parts.append("<tr>" + "".join(
                    f"<td>{_escape(str(c))}</td>" for c in row) + "</tr>")
            parts.append("</table>")
        if s.get("figures"):
            for fig in s["figures"]:
                b64 = figure_to_png_base64(fig)
                parts.append(f"<img src='data:image/png;base64,{b64}'>")

    parts.append("</body></html>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))


def _escape(s):
    import html
    return html.escape(str(s))


# --------------------------------------------------------------------------- #
# Word (.docx)                                                                 #
# --------------------------------------------------------------------------- #

def write_docx_report(path, title, sections):
    """Write a Microsoft Word (.docx) report."""
    from docx import Document
    from docx.shared import Pt, RGBColor, Inches
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    doc = Document()
    doc.add_heading(title, level=0)

    for s in sections:
        if s.get("heading"):
            doc.add_heading(s["heading"], level=1)
        if s.get("text"):
            doc.add_paragraph(s["text"])
        if s.get("lines"):
            p = doc.add_paragraph()
            run = p.add_run("\n".join(s["lines"]))
            run.font.name = "Consolas"
            run.font.size = Pt(8.5)
        if s.get("table"):
            t = s["table"]
            table = doc.add_table(rows=1, cols=len(t["header"]))
            table.style = "Light Grid Accent 1"
            hdr = table.rows[0].cells
            for i, h in enumerate(t["header"]):
                hdr[i].text = str(h)
                for para in hdr[i].paragraphs:
                    for r in para.runs:
                        r.bold = True
            for row in t["rows"]:
                cells = table.add_row().cells
                for i, c in enumerate(row):
                    cells[i].text = str(c)
        if s.get("figures"):
            for fig in s["figures"]:
                png = figure_to_png_bytes(fig, dpi=140)
                doc.add_picture(io.BytesIO(png), width=Inches(6.2))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.save(path)


# --------------------------------------------------------------------------- #
# PDF                                                                          #
# --------------------------------------------------------------------------- #

def write_pdf_report(path, title, sections):
    """Write a PDF report using reportlab."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                    Preformatted, Table, TableStyle, Image)

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="H1x", parent=styles["Title"], fontSize=20, spaceAfter=14,
        textColor=colors.HexColor("#143c5a")))
    styles.add(ParagraphStyle(
        name="H2x", parent=styles["Heading2"], fontSize=13, spaceBefore=10,
        spaceAfter=4, textColor=colors.HexColor("#1d5f8a")))
    mono = ParagraphStyle(
        name="Mono", parent=styles["Code"], fontSize=8, leading=11,
        spaceAfter=6)

    def esc(s):
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    doc = SimpleDocTemplate(path, pagesize=A4,
                            leftMargin=0.7 * inch, rightMargin=0.7 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.7 * inch)
    story = [Paragraph(esc(title), styles["H1x"])]

    for s in sections:
        if s.get("heading"):
            story.append(Paragraph(esc(s["heading"]), styles["H2x"]))
        if s.get("text"):
            story.append(Paragraph(esc(s["text"]), styles["BodyText"]))
        if s.get("lines"):
            story.append(Preformatted("\n".join(s["lines"]), mono))
        if s.get("table"):
            t = s["table"]
            data = [[str(h) for h in t["header"]]]
            data += [[str(c) for c in row] for row in t["rows"]]
            tbl = Table(data, repeatRows=1)
            tbl.setStyle(TableStyle([
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef4f8")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]))
            story.append(tbl)
            story.append(Spacer(1, 8))
        if s.get("figures"):
            for fig in s["figures"]:
                png = figure_to_png_bytes(fig, dpi=140)
                img = Image(io.BytesIO(png), width=6.0 * inch, height=4.6 * inch)
                story.append(img)
                story.append(Spacer(1, 6))

    doc.build(story)


# --------------------------------------------------------------------------- #
# Excel (.xlsx) with embedded charts                                          #
# --------------------------------------------------------------------------- #

def _sheet(wb, title):
    ws = wb.active if wb.active.title == "Sheet" else None
    if ws is None or ws.max_row > 1:
        ws = wb.create_sheet(title=title)
    else:
        ws.title = title
    return ws


def write_excel(path, frequency=None, Z=None, Z_model=None, fit=None,
                kk=None, drt=None, autofit=None, circuit_units=None):
    """
    Write a full Excel workbook: data (with Nyquist/Bode charts), fit results
    and statistics, KK, DRT and auto-fit ranking.
    """
    from openpyxl import Workbook
    from openpyxl.chart import ScatterChart, Reference, Series

    wb = Workbook()

    # ---- Data sheet ---------------------------------------------------- #
    if frequency is not None and Z is not None:
        ws = _sheet(wb, "Data")
        headers = ["frequency_Hz", "Zre", "Zim", "|Z|", "phase_deg"]
        if Z_model is not None:
            headers += ["Zre_model", "Zim_model"]
        ws.append(headers)
        for i in range(len(frequency)):
            row = [float(frequency[i]), float(Z.real[i]), float(Z.imag[i]),
                   float(abs(Z[i])), float(np.degrees(np.angle(Z[i])))]
            if Z_model is not None:
                row += [float(Z_model.real[i]), float(Z_model.imag[i])]
            ws.append(row)
        n = len(frequency)

        # Nyquist chart: x = Zre, y = -Zim
        nyq = ScatterChart()
        nyq.title = "Nyquist"
        nyq.x_axis.title = "Z' (ohm)"
        nyq.y_axis.title = "-Z'' (ohm)"
        xref = Reference(ws, min_col=2, min_row=1, max_row=n + 1)
        yref = Reference(ws, min_col=3, min_row=1, max_row=n + 1)
        # need actual y = -Zim; add a helper column
        ws.cell(row=1, column=max(len(headers), 7) + 1, value="-Zim")
        for i in range(n):
            ws.cell(row=i + 2, column=max(len(headers), 7) + 1,
                    value=float(-Z.imag[i]))
        negcol = max(len(headers), 7) + 1
        yref = Reference(ws, min_col=negcol, min_row=1, max_row=n + 1)
        ser = Series(yref, xref, title="data")
        ser.marker.symbol = "circle"
        ser.marker.size = 4
        ser.graphicalProperties.line.noFill = True
        nyq.series.append(ser)
        if Z_model is not None:
            xm = Reference(ws, min_col=6, min_row=1, max_row=n + 1)
            ym = Reference(ws, min_col=7, min_row=1, max_row=n + 1)
            # model -Zim helper
            ws.cell(row=1, column=negcol + 1, value="-Zim_model")
            for i in range(n):
                ws.cell(row=i + 2, column=negcol + 1,
                        value=float(-Z_model.imag[i]))
            ym = Reference(ws, min_col=negcol + 1, min_row=1, max_row=n + 1)
            ser2 = Series(ym, xm, title="model")
            ser2.marker.symbol = "none"
            ser2.graphicalProperties.line.width = 15000
            nyq.series.append(ser2)
        ws.add_chart(nyq, "I2")

        # Bode chart: |Z| vs log f
        bode = ScatterChart()
        bode.title = "Bode"
        bode.x_axis.title = "frequency (Hz)"
        bode.y_axis.title = "|Z| (ohm)"
        bode.x_axis.scaling.logBase = 10
        bode.y_axis.scaling.logBase = 10
        fxref = Reference(ws, min_col=1, min_row=1, max_row=n + 1)
        mref = Reference(ws, min_col=4, min_row=1, max_row=n + 1)
        sm = Series(mref, fxref, title="|Z|")
        sm.marker.symbol = "circle"
        sm.marker.size = 4
        sm.graphicalProperties.line.noFill = True
        bode.series.append(sm)
        ws.add_chart(bode, "I22")

    # ---- Fit sheet ------------------------------------------------------ #
    if fit is not None:
        ws = _sheet(wb, "Fit")
        ws.append(["Parameter", "Value", "Std error", "Rel. error (%)",
                   "Unit", "Fixed"])
        for i, nm in enumerate(fit.parameter_names):
            u = (circuit_units or {}).get(nm, "")
            ws.append([nm, float(fit.values[i]),
                       float(fit.std_errors[i]) if np.isfinite(fit.std_errors[i]) else None,
                       float(fit.relative_errors[i]) if np.isfinite(fit.relative_errors[i]) else None,
                       u, bool(fit.fixed[i])])
        ws.append([])
        ws.append(["Statistic", "Value"])
        stats = [
            ("Circuit", fit.circuit_text),
            ("Weighting", fit.weights_mode),
            ("Data points", fit.n_points),
            ("Free parameters", fit.n_free),
            ("SSE (weighted)", fit.chi2),
            ("Reduced chi^2", fit.red_chi2),
            ("RMS residual", fit.rms),
            ("Relative RMS (%)", 100.0 * fit.rms),
            ("AIC", fit.aic),
            ("BIC", fit.bic),
            ("Converged", fit.success),
            ("Function evals", fit.nfev),
        ]
        for k, v in stats:
            ws.append([k, v if not isinstance(v, float) or np.isfinite(v) else None])

    # ---- KK sheet ------------------------------------------------------- #
    if kk is not None:
        ws = _sheet(wb, "Kramers-Kronig")
        rows = [
            ("Result", "VALID" if kk.passed else "INVALID"),
            ("RC elements", kk.n_rc),
            ("chi^2", kk.chi2),
            ("RMS residual (%)", kk.rms),
            ("Threshold (%)", kk.threshold),
            ("max |dZ'|/|Z| (%)", float(np.max(kk.rel_real))),
            ("max |dZ''|/|Z| (%)", float(np.max(kk.rel_imag))),
        ]
        for k, v in rows:
            ws.append([k, v])

    # ---- DRT sheet ------------------------------------------------------ #
    if drt is not None:
        ws = _sheet(wb, "DRT")
        ws.append(["ln_tau", "tau_s", "frequency_Hz", "gamma", "peak"])
        peak_idx = set(int(p) for p in drt.peaks)
        for i in range(len(drt.tau)):
            ws.append([float(drt.ln_tau[i]), float(drt.tau[i]),
                       float(drt.frequency[i]), float(drt.gamma[i]),
                       "peak" if i in peak_idx else ""])
        ws.append([])
        ws.append(["lambda", drt.lam])
        ws.append(["R_inf", drt.r_inf])
        ws.append(["RMS residual (%)", drt.rms])

    # ---- Auto-fit sheet ------------------------------------------------- #
    if autofit is not None:
        ws = _sheet(wb, "Model selection")
        ws.append(["Rank", "Model", "Circuit", "Match %", "AIC", "Red chi^2",
                   "RMS (%)", "Sum element error (%)", "Note"])
        for m in autofit.models:
            ws.append([m.rank, m.name, m.circuit,
                       m.match_pct if hasattr(m, "match_pct") else None,
                       m.aic if np.isfinite(m.aic) else None,
                       m.red_chi2 if np.isfinite(m.red_chi2) else None,
                       m.rms if np.isfinite(m.rms) else None,
                       m.param_err_sum if (hasattr(m, "param_err_sum")
                                           and np.isfinite(m.param_err_sum))
                       else None,
                       m.note])

    wb.save(path)
