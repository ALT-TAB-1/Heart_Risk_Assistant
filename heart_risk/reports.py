"""Generate downloadable hospital reports from confirmed values only."""

from __future__ import annotations

import io
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

DISCLAIMER = (
    "Educational prototype, not a medical device. This report is not a diagnosis "
    "or a substitute for clinical review. In an emergency call 112."
)


def generate_hospital_report(
    patient: dict[str, Any],
    values: dict[str, Any],
    probability: float,
    factors: list[str],
    follow_up: list[str],
) -> bytes:
    if not 0 <= probability <= 1:
        raise ValueError("Risk probability must be between 0 and 1")
    output = io.BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="Heart Risk Assistant - Educational Report",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#7f1d3a"),
        alignment=TA_CENTER,
    )
    story = [
        Paragraph("Heart Risk Assistant", title_style),
        Paragraph("Educational prototype report - requires clinician review", styles["Heading2"]),
        Spacer(1, 8),
        Paragraph("<b>Patient</b>", styles["Heading3"]),
        Paragraph(f"Name: {escape(str(patient.get('name', 'Not provided')))}", styles["BodyText"]),
        Paragraph(f"Age: {escape(str(patient.get('age', 'Not provided')))}", styles["BodyText"]),
        Paragraph(f"Record ID: {escape(str(patient.get('id', 'Not provided')))}", styles["BodyText"]),
        Spacer(1, 6),
        Paragraph("<b>Confirmed values</b>", styles["Heading3"]),
    ]
    value_rows = [["Field", "Confirmed value"]]
    for field, value in values.items():
        value_rows.append([escape(str(field)), escape("Not provided" if value is None else str(value))])
    table = Table(value_rows, colWidths=[60 * mm, 110 * mm], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#7f1d3a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f1f2")]),
            ]
        )
    )
    story.extend([table, Spacer(1, 10)])
    story.extend(
        [
            Paragraph("<b>Model estimate</b>", styles["Heading3"]),
            Paragraph(f"Estimated 10-year probability: {probability * 100:.1f}%", styles["BodyText"]),
            Paragraph("This is an experimental model output, not a clinical risk classification.", styles["BodyText"]),
            Spacer(1, 6),
            Paragraph("<b>Model-associated factors</b>", styles["Heading3"]),
            Paragraph(escape(", ".join(factors) if factors else "No factors listed"), styles["BodyText"]),
            Spacer(1, 6),
            Paragraph("<b>Rule-based follow-up suggestions</b>", styles["Heading3"]),
        ]
    )
    story.extend(
        Paragraph(f"- {escape(str(text))}", styles["BodyText"])
        for text in (follow_up or ["Discuss these results with a healthcare professional."])
    )
    story.extend(
        [
            Spacer(1, 12),
            Paragraph(f"<b>{escape(DISCLAIMER)}</b>", styles["BodyText"]),
        ]
    )
    document.build(story)
    return output.getvalue()
