"""PDF report for one analysis (uses reportlab)."""
import io
from datetime import datetime

import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _png(img, max_w_mm=55):
    """Wrap a PIL image for reportlab, keeping its aspect ratio."""
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    buf.seek(0)
    w_pts = max_w_mm * mm
    return RLImage(buf, width=w_pts, height=w_pts * img.height / img.width)


def build_report(result, filename="image"):
    """Return the PDF as bytes."""
    styles = getSampleStyleSheet()
    out = io.BytesIO()
    doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm,
                            title="ForgeLens analysis report")
    story = [Paragraph("ForgeLens analysis report", styles["Title"]),
             Paragraph(f"File: {filename}<br/>Generated: "
                       f"{datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["Normal"]),
             Spacer(1, 6 * mm)]

    verdict_colour = colors.HexColor("#B42318") if result.verdict == "Forged" else colors.HexColor("#067647")
    story.append(Paragraph(
        f'<font color="{verdict_colour.hexval()}" size="18"><b>{result.verdict.upper()}</b></font>'
        f"&nbsp;&nbsp; score {result.score:.2f} (threshold {result.threshold:.2f}, mode {result.mode})",
        styles["Normal"]))
    story.append(Spacer(1, 4 * mm))

    rows = [["Module", "Score"]] + [
        [name, "n/a" if value is None else f"{value:.3f}"] for name, value in result.scores.items()]
    table = Table(rows, colWidths=[60 * mm, 30 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB"))]))
    story += [table, Spacer(1, 5 * mm)]

    pictures = [("Analysed image", result.original)]
    if result.heatmap is not None:
        pictures.append(("Grad-CAM heatmap", result.heatmap))
    pictures.append(("Tamper mask", result.mask))
    pictures.append(("ELA map", result.ela_image))
    cells = [[_png(img) for _, img in pictures], [Paragraph(label, styles["Normal"]) for label, _ in pictures]]
    story.append(Table(cells))
    story.append(Spacer(1, 5 * mm))

    for note in result.notes:
        story.append(Paragraph(f"Note: {note}", styles["Italic"]))
    total = sum(result.timings_ms.values())
    story.append(Paragraph(f"Analysis time: {total:.0f} ms", styles["Normal"]))
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph(
        "This result is a probability produced by an automated prototype. It is not legal "
        "proof and should be reviewed by a person.", styles["Italic"]))
    doc.build(story)
    return out.getvalue()
