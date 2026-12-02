"""Builds real PDFs (via reportlab) with headers, footers, headings, wrapped prose and table rows."""

import io
import textwrap

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

HEADER = "ACME Corp Annual Report 2025"

SAMPLE_PAGES: list[list[str]] = [
    [
        "Business Overview",
        "ACME Corp designs and manufactures industrial sensors for the automotive and energy sectors. "
        "The company operates twelve factories across Europe and Asia and employs about nine thousand people. "
        "Its strategy focuses on predictive maintenance products that reduce downtime for customers.",
    ],
    [
        "Financial Results",
        "Revenue grew steadily during the year, driven by strong demand for predictive maintenance sensors. "
        "The table below summarises the key figures in millions of US dollars.",
        "Metric 2025 2024",
        "Revenue 4,210 3,650",
        "Net income 512 440",
    ],
    [
        "Risk Factors",
        "Supply chain disruption is the most significant risk facing the company. A shortage of semiconductor "
        "components could delay production and harm customer relationships. Currency fluctuations also affect "
        "reported earnings because roughly half of revenue is generated outside the United States.",
        "Regulatory Risk",
        "Changes in environmental regulation may increase compliance costs for the manufacturing sites.",
    ],
    [
        "Outlook",
        "Management expects continued growth in 2026 supported by new product launches and expansion in Asia.",
    ],
]


def make_pdf(
    pages: list[list[str]] | None = None,
    header: str | None = HEADER,
    footers: bool = True,
    title: str | None = "ACME Annual Report 2025",
) -> bytes:
    pages = SAMPLE_PAGES if pages is None else pages
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    if title:
        pdf.setTitle(title)
    pdf.setAuthor("ACME Investor Relations")
    for number, lines in enumerate(pages, start=1):
        pdf.setFont("Helvetica", 9)
        if header:
            pdf.drawString(50, 810, header)
        if footers:
            pdf.drawString(280, 30, f"Page {number}")
        y = 770
        for line in lines:
            is_heading = len(line.split()) <= 3 and not line.endswith(".") and not any(c.isdigit() for c in line)
            pdf.setFont("Helvetica-Bold" if is_heading else "Helvetica", 12 if is_heading else 10)
            for wrapped in textwrap.wrap(line, width=95) or [""]:
                pdf.drawString(50, y, wrapped)
                y -= 14
            y -= 6
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()
