"""Server-side ReportLab PDF generator for bank-style Sanction & Adverse Action letters."""

from __future__ import annotations

import io
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from ml.features import format_inr


def _pdf_money(value: Any) -> str:
    # ReportLab built-in Helvetica lacks the ₹ glyph on some viewers; use 'INR ' cleanly.
    return format_inr(value).replace("₹ ", "INR ")


def generate_decision_pdf(
    record_id: str,
    evaluated_at: str,
    application: dict[str, Any],
    result: dict[str, Any],
    explanation: dict[str, Any],
    recourse: list[dict[str, Any]] | None = None,
    model_version: str = "3.0.0",
) -> bytes:
    """Build a crisp printable Sanction / Adverse Action PDF decision letter in memory."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"CrediLens Decision Report {record_id}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CLTitle", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#0f172a"), spaceAfter=4
    )
    sub_style = ParagraphStyle(
        "CLSub", parent=styles["Normal"], fontSize=9.5, textColor=colors.HexColor("#475569"), spaceAfter=10
    )
    section_style = ParagraphStyle(
        "CLSection",
        parent=styles["Heading2"],
        fontSize=11.5,
        textColor=colors.HexColor("#1d4ed8"),
        spaceBefore=12,
        spaceAfter=5,
    )
    body_style = ParagraphStyle("CLBody", parent=styles["Normal"], fontSize=9.5, leading=13, spaceAfter=4)

    tone = result.get("decision_tone", "review")
    banner_bg = (
        colors.HexColor("#ecfdf5")
        if tone == "approved"
        else (colors.HexColor("#fef2f2") if tone == "rejected" else colors.HexColor("#fffbeb"))
    )
    banner_fg = (
        colors.HexColor("#065f46")
        if tone == "approved"
        else (colors.HexColor("#991b1b") if tone == "rejected" else colors.HexColor("#92400e"))
    )

    elements: list[Any] = [
        Paragraph("CrediLens — In-Principle Credit Decision Letter", title_style),
        Paragraph(
            f"Decision ID: <b>{record_id}</b> &nbsp;|&nbsp; Evaluated: {evaluated_at} &nbsp;|&nbsp; "
            f"Model Version: {model_version} &nbsp;|&nbsp; PAN: {application.get('pan') or 'N/A'}",
            sub_style,
        ),
    ]

    # Decision Banner Table
    decision_text = result.get("decision", "Unknown")
    headline = (
        "Application Declined — Adverse Action Notice"
        if tone == "rejected"
        else f"Recommended Exposure: {_pdf_money(result.get('recommended_loan', 0))} ({result.get('approval_percentage', 0)}%)"
    )
    banner = Table(
        [
            [
                Paragraph(
                    f"<b><font size=14 color='{banner_fg.hexval()}'>{decision_text}</font></b><br/>"
                    f"<font size=9.5 color='#334155'>{headline}</font>",
                    body_style,
                )
            ]
        ],
        colWidths=[174 * mm],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), banner_bg),
                ("BOX", (0, 0), (-1, -1), 1, banner_fg),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ]
        )
    )
    elements.extend([banner, Spacer(1, 6)])

    # Key Credit Metrics Summary Table
    elements.append(Paragraph("1. Credit Economics & Underwriting Summary", section_style))
    summary_rows = [
        ["Metric", "Value", "Metric", "Value"],
        [
            "Requested Loan",
            _pdf_money(result.get("requested_loan", 0)),
            "Recommended Loan",
            _pdf_money(result.get("recommended_loan", 0)),
        ],
        [
            "Default PD (90% Band)",
            f"{result.get('risk_pct', 0)}% ({result.get('pd_low_pct', 0)}%-{result.get('pd_high_pct', 0)}%)",
            "Risk Category",
            str(result.get("risk_category", "")),
        ],
        [
            "Total FOIR",
            f"{result.get('foir_pct', 0)}% (Cap: {result.get('safe_foir_limit_pct', 50)}%)",
            "Offered APR (Risk-Based)",
            f"{result.get('offered_apr_pct', result.get('indicative_apr_pct', 0))}% p.a.",
        ],
        [
            "LGD / EAD",
            f"{result.get('lgd_pct', 0)}% / {_pdf_money(result.get('ead', 0))}",
            "Expected Loss (PDxLGDxEAD)",
            _pdf_money(result.get("diagnostic_expected_loss", result.get("expected_loss", 0))),
        ],
        [
            "FOIR Safe EMI Cap",
            _pdf_money(result.get("safe_emi_capacity", 0)),
            "ML Affordable EMI (90% Band)",
            f"{_pdf_money(result.get('ml_predicted_emi', 0))}",
        ],
    ]
    tbl = Table(summary_rows, colWidths=[45 * mm, 42 * mm, 48 * mm, 39 * mm])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(tbl)

    # Adverse Action Codes (when not cleanly Approved)
    aa_codes = result.get("adverse_action_codes", [])
    if aa_codes:
        elements.append(Paragraph("2. Standardized Adverse Action / Caution Reason Codes", section_style))
        for item in aa_codes:
            elements.append(Paragraph(f"• <b>{item['code']}</b>: {item['reason']}", body_style))

    # Top TreeSHAP Risk Drivers
    elements.append(Paragraph("3. Explainable AI — Top TreeSHAP Drivers", section_style))
    shap_rows = [["Feature", "Applicant Value", "Impact", "SHAP (log-odds)"]]
    for item in explanation.get("top_contributions", [])[:8]:
        val_txt = str(item.get("display_value", "")).replace("₹ ", "INR ")
        direction = "Increases Risk" if item.get("direction") == "increases_risk" else "Reduces Risk"
        shap_rows.append([str(item.get("label", "")), val_txt, direction, f"{float(item.get('shap_value', 0)):+.4f}"])
    stbl = Table(shap_rows, colWidths=[64 * mm, 44 * mm, 34 * mm, 32 * mm])
    stbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    elements.append(stbl)

    # Counterfactual Recourse Path to Approval
    if recourse:
        elements.append(Paragraph("4. Actionable Path to Approval (Mutable Factors Only)", section_style))
        for rec in recourse[:3]:
            changes_str = "; ".join(str(c).replace("₹ ", "INR ").replace("→", "->") for c in rec.get("changes", []))
            elements.append(
                Paragraph(
                    f"• <b>{rec.get('title', '').replace('₹ ', 'INR ')}</b> "
                    f"({rec.get('new_decision')}, PD {rec.get('new_pd_pct')}%): {changes_str}",
                    body_style,
                )
            )

    elements.append(Spacer(1, 10))
    elements.append(
        Paragraph(
            "<i>Disclaimer: Generated by CrediLens (M.Tech Final Year Project) using synthetic INR-calibrated "
            "training data for academic demonstration only. Not an offer of credit or legal financial advice.</i>",
            sub_style,
        )
    )

    doc.build(elements)
    return buf.getvalue()
