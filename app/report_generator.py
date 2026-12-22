"""Generate a privacy-conscious PDF career report in memory."""

from __future__ import annotations

import io
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.graphics.shapes import Drawing, Path, Polygon
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


YELLOW = colors.HexColor("#E6C744")
INK = colors.HexColor("#000000")
LIGHT = colors.HexColor("#F4F6F5")


def _career_match_logo() -> Drawing:
    """Website CM mark in vector form, using the original 100 x 100 SVG coordinates."""
    drawing = Drawing(38, 38)
    drawing.hAlign = "CENTER"
    drawing.translate(0, 38)
    drawing.scale(0.38, -0.38)
    ink = colors.HexColor("#111111")

    # Two semicircles form the C.
    c = Path(fillColor=ink, strokeColor=None)
    c.moveTo(51, 11)
    c.lineTo(42, 11)
    k = 0.5522847498  # Quarter-circle Bezier control distance per unit radius.
    a, b = 39 * k, 22 * k
    c.curveTo(42 - a, 11, 3, 50 - a, 3, 50)
    c.curveTo(3, 50 + a, 42 - a, 89, 42, 89)
    c.lineTo(51, 89)
    c.lineTo(51, 72)
    c.lineTo(42, 72)
    c.curveTo(42 - b, 72, 20, 50 + b, 20, 50)
    c.curveTo(20, 50 - b, 42 - b, 28, 42, 28)
    c.lineTo(51, 28)
    c.closePath()
    drawing.add(c)
    drawing.add(Polygon(
        points=[33, 62, 33, 39, 47, 39, 64, 56, 81, 39, 96, 39, 96, 89,
                80, 89, 80, 61, 64, 77, 48, 61, 48, 62],
        fillColor=ink, strokeColor=None,
    ))

    star = Path(fillColor=YELLOW, strokeColor=None)
    x, y = 74, 1
    star.moveTo(x, y)
    for cx, cy, end_x, end_y in (
        (76, 22, 96, 23), (76, 25, 74, 44),
        (72, 25, 52, 23), (72, 22, 74, 1),
    ):
        star.curveTo((x + 2 * cx) / 3, (y + 2 * cy) / 3,
                     (end_x + 2 * cx) / 3, (end_y + 2 * cy) / 3, end_x, end_y)
        x, y = end_x, end_y
    star.closePath()
    drawing.add(star)
    return drawing


def generate_career_report(analysis: dict[str, Any], career: str) -> bytes:
    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="CareerMatch AI Career Report",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom",
        parent=styles["Title"],
        textColor=INK,
        alignment=TA_CENTER,
        fontSize=22,
        leading=26,
    )
    heading_style = ParagraphStyle(
        "HeadingCustom",
        parent=styles["Heading2"],
        textColor=INK,
        fontSize=13,
        leading=17,
        spaceBefore=8,
    )
    body_style = ParagraphStyle(
        "BodyCustom",
        parent=styles["BodyText"],
        textColor=INK,
        fontSize=9,
        leading=13,
    )
    gap = analysis["skill_gaps"][career]
    story = [
        _career_match_logo(),
        Spacer(1, 4 * mm),
        Paragraph("CareerMatch AI", title_style),
        Paragraph(
            "AI-Powered Career Guidance and Skill Gap Analysis",
            ParagraphStyle(
                "Subtitle",
                parent=body_style,
                alignment=TA_CENTER,
                textColor=colors.HexColor("#626762"),
            ),
        ),
        Spacer(1, 8 * mm),
        Paragraph("Top Career Recommendations", heading_style),
    ]

    recommendation_rows = [["Rank", "Career", "Hybrid ranking score"]]
    recommendation_rows += [
        [str(item["rank"]), item["career"], f"{item['score']:.4f}"]
        for item in analysis["recommendations"]
    ]
    recommendation_table = Table(recommendation_rows, colWidths=[18 * mm, 82 * mm, 50 * mm])
    recommendation_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), INK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("LINEBELOW", (0, 0), (-1, 0), 1.5, YELLOW),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#E2E5E2")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story += [
        recommendation_table,
        Paragraph("Selected Career Skill Analysis", heading_style),
        Paragraph(
            f"<b>{career}</b> - Skill match: "
            f"{gap['match_percentage']:.1f}% | Jaccard similarity: "
            f"{gap['jaccard_similarity']:.3f}",
            body_style,
        ),
        Paragraph(
            "<b>Detected skills:</b> "
            + (", ".join(gap["detected_skills"]) or "None detected"),
            body_style,
        ),
        Paragraph(
            "<b>Matched reference skills:</b> "
            + (", ".join(gap["matched_skills"]) or "None"),
            body_style,
        ),
        Paragraph(
            "<b>Missing reference skills:</b> "
            + (", ".join(gap["missing_skills"]) or "None"),
            body_style,
        ),
        Paragraph("Suggested Learning Priorities", heading_style),
    ]

    priorities = analysis["learning_priorities"][career]
    if priorities:
        priority_text = "<br/>".join(
            f"{index}. {item['skill']} "
            f"(observed in {item['percentage']:.2f}% of relevant postings)"
            for index, item in enumerate(priorities[:10], start=1)
        )
    else:
        priority_text = "No missing reference skills were identified."
    story += [
        Paragraph(priority_text, body_style),
        Paragraph("Supporting Prediction Keywords", heading_style),
        Paragraph(
            ", ".join(
                item["keyword"] for item in analysis["explanation"]["keywords"]
            )
            or "No positive keyword contributors were found.",
            body_style,
        ),
        Paragraph("Analysis Limitations", heading_style),
        Paragraph(
            "Skills are detected through text matching and do not verify proficiency. "
            "Reference profiles reflect historically mentioned skills, not universal "
            "job requirements. Hybrid ranking scores combine skill overlap with SVM "
            "rankings and are not probabilities or guarantees of career suitability.",
            body_style,
        ),
        Spacer(1, 8 * mm),
        Paragraph(
            "Generated locally by CareerMatch AI. No resume text is included in this report.",
            ParagraphStyle(
                "Footer",
                parent=body_style,
                alignment=TA_CENTER,
                textColor=colors.HexColor("#6B7280"),
            ),
        ),
    ]

    document.build(story)
    return buffer.getvalue()
