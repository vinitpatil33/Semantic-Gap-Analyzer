"""Detailed PDF report exporter using ReportLab."""

from io import BytesIO
from typing import List
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import (
    STATUS_ADDITIONAL,
    STATUS_COLORS,
    STATUS_CONFLICTING,
    STATUS_COVERED,
    STATUS_MISSING,
    STATUS_PARTIAL,
)
from src.models import AnalysisReport, GapFinding

PRIORITY_ORDER = {
    STATUS_CONFLICTING: 0,
    STATUS_MISSING: 1,
    STATUS_PARTIAL: 2,
    STATUS_ADDITIONAL: 3,
    STATUS_COVERED: 4,
}


def _safe_text(text: str) -> str:
    """Escape XML entities and normalize newlines for ReportLab Paragraph."""
    if not text:
        return ""
    cleaned = escape(str(text))
    return cleaned.replace("\n", "<br/>")


def _add_page_number(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(0.75 * inch, 0.45 * inch, "Semantic Gap Analyzer — Evidence-Based Audit Report")
    canvas.drawRightString(letter[0] - 0.75 * inch, 0.45 * inch, f"Page {doc.page}")
    canvas.restoreState()


def generate_pdf_report(report: AnalysisReport) -> bytes:
    """Render an AnalysisReport into a styled multi-page PDF document and return bytes."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="Semantic Gap Analysis Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=20,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=14,
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        textColor=colors.HexColor("#1E293B"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyTextCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=6,
    )
    small_style = ParagraphStyle(
        "SmallTextCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#334155"),
        spaceAfter=4,
    )

    story: List[object] = []
    s = report.summary

    # Header
    story.append(Paragraph("Semantic Gap Analyzer — Audit Report", title_style))
    meta_lines = (
        f"<b>Generated:</b> {_safe_text(report.generated_at)} &nbsp;|&nbsp; "
        f"<b>Engine:</b> {_safe_text(s.analysis_mode)}<br/>"
        f"<b>Client Documentation:</b> {_safe_text(', '.join(s.client_documents))}<br/>"
        f"<b>Company Documentation:</b> {_safe_text(', '.join(s.company_documents))}"
    )
    story.append(Paragraph(meta_lines, subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#CBD5E1")))
    story.append(Spacer(1, 10))

    # Executive Summary
    story.append(Paragraph("1. Executive Summary", h2_style))
    story.append(Paragraph(_safe_text(s.executive_summary), body_style))

    # Coverage & Distribution Table
    story.append(Paragraph("2. Documentation Coverage &amp; Gap Metrics", h2_style))
    metrics_data = [
        ["Metric", "Value", "Classification", "Count"],
        ["Client Requirements Analyzed", str(s.total_client_requirements), "Covered", str(s.covered_count)],
        ["Company Clauses Analyzed", str(s.total_company_clauses), "Partially Covered", str(s.partially_covered_count)],
        ["Strict Coverage (%)", f"{s.strict_coverage_pct:.1f}%", "Missing", str(s.missing_count)],
        ["Weighted Coverage (%)", f"{s.weighted_coverage_pct:.1f}%", "Conflicting", str(s.conflicting_count)],
        ["Mean Top Cosine Similarity", f"{s.average_similarity:.3f}", "Additional (Company)", str(s.additional_count)],
    ]
    metrics_table = Table(metrics_data, colWidths=[2.1 * inch, 1.2 * inch, 2.2 * inch, 1.4 * inch])
    metrics_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ALIGN", (1, 1), (1, -1), "CENTER"),
                ("ALIGN", (3, 1), (3, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(metrics_table)
    story.append(Spacer(1, 12))

    # Detailed Findings
    story.append(Paragraph("3. Detailed Gap Findings &amp; Supporting Evidence", h2_style))
    ordered_findings: List[GapFinding] = sorted(
        report.findings,
        key=lambda f: (PRIORITY_ORDER.get(f.classification, 99), f.finding_id),
    )

    for finding in ordered_findings:
        badge_hex = STATUS_COLORS.get(finding.classification, "#475569")
        header_html = (
            f"<b>{_safe_text(finding.finding_id)}</b> "
            f"[{_safe_text(finding.requirement_ref or finding.finding_id)}] &nbsp; "
            f"<font color='{badge_hex}'><b>{_safe_text(finding.classification.upper())}</b></font> "
            f"&nbsp;|&nbsp; <b>Severity:</b> {_safe_text(finding.severity)} "
            f"&nbsp;|&nbsp; <b>Max Similarity:</b> {finding.max_similarity:.2f}"
        )

        source_html = (
            f"<b>Source:</b> {_safe_text(finding.source_doc)} "
            f"({_safe_text(finding.source_location)}, Section: {_safe_text(finding.source_section)})"
        )
        req_label = "Company Clause" if finding.direction == "company_additional" else "Client Requirement"
        req_html = f"<b>{_safe_text(req_label)}:</b> {_safe_text(finding.requirement_text)}"

        # Build concise evidence block
        if finding.evidence_matches:
            ev_lines = []
            for idx, m in enumerate(finding.evidence_matches[:2]):
                snippet = m.text[:260] + ("..." if len(m.text) > 260 else "")
                ev_lines.append(
                    f"({idx + 1}) <i>{_safe_text(m.doc_name)} [{_safe_text(m.location_label)}] "
                    f"(sim={m.similarity:.2f}):</i> &ldquo;{_safe_text(snippet)}&rdquo;"
                )
            ev_html = "<b>Supporting Evidence:</b><br/>" + "<br/>".join(ev_lines)
        else:
            ev_html = "<b>Supporting Evidence:</b> None retrieved."

        exp_html = f"<b>Analysis:</b> {_safe_text(finding.explanation)}"
        act_html = f"<b>Recommended Corrective Action:</b> {_safe_text(finding.recommended_action)}"

        card_rows = [
            [Paragraph(header_html, body_style)],
            [Paragraph(source_html, small_style)],
            [Paragraph(req_html, small_style)],
            [Paragraph(ev_html, small_style)],
            [Paragraph(exp_html, small_style)],
            [Paragraph(act_html, small_style)],
        ]
        card = Table(card_rows, colWidths=[6.9 * inch])
        card.setStyle(
            TableStyle(
                [
                    ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                    ("LINEABOVE", (0, 0), (-1, 0), 2.5, colors.HexColor(badge_hex)),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F8FAFC")),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.append(card)
        story.append(Spacer(1, 8))

    doc.build(story, onFirstPage=_add_page_number, onLaterPages=_add_page_number)
    return buffer.getvalue()
