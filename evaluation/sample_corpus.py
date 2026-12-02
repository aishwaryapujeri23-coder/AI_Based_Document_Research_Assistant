"""Synthetic sample corpus: two fictional annual reports ("Helios Dynamics plc", FY2025 and FY2024).

WHY SYNTHETIC: the build environment cannot download public reports, and a corpus we control gives exact ground truth
(every figure and page is known) for evaluation. The documents are clearly labelled fictional. You can run the same
pipeline on any real annual report; only the evaluation dataset (which refers to these two files) is specific to them.

Facts are defined once here. Totals are checked in tests (segments sum to revenue, margins are consistent).
"""

import io
import textwrap
from dataclasses import dataclass
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

DISCLAIMER = "FICTIONAL SAMPLE DOCUMENT generated for software testing. Helios Dynamics plc does not exist."


@dataclass(frozen=True)
class SampleReport:
    filename: str
    title: str
    header: str
    pages: list[list[str]]  # each page: lines; short lines without a final period are rendered as headings


FY2025 = SampleReport(
    filename="Helios_Dynamics_Annual_Report_FY2025.pdf",
    title="Helios Dynamics plc Annual Report FY2025",
    header="Helios Dynamics plc | Annual Report FY2025",
    pages=[
        [
            "Business Overview",
            "Helios Dynamics designs and manufactures industrial sensors and control systems for the industrial automation, "
            "automotive and energy sectors. At the end of fiscal 2025 the company employed 9,100 people and operated "
            "12 manufacturing facilities across Europe and Asia.",
            "Our strategy centres on predictive maintenance products that reduce unplanned downtime for customers. "
            "In fiscal 2025 the company expanded its Asian footprint with a new facility in Vietnam.",
            DISCLAIMER,
        ],
        [
            "Financial Highlights",
            "The table below summarises the key financial results in millions of US dollars, except per share data.",
            "Metric FY2025 FY2024",
            "Revenue 4,210 3,650",
            "Gross profit 1,684 1,424",
            "Operating income 673 548",
            "Net income 512 440",
            "Diluted EPS 2.05 1.76",
            "Free cash flow 389 310",
        ],
        [
            "Management Discussion and Analysis",
            "Revenue increased during fiscal 2025, driven by strong demand for predictive maintenance sensors in the automotive "
            "segment and by price increases in the industrial segment. Gross margin improved as a result of a more favourable "
            "product mix and lower freight costs.",
            "Revenue by segment is shown below in millions of US dollars.",
            "Segment FY2025 FY2024",
            "Industrial 1,900 1,700",
            "Automotive 1,500 1,250",
            "Energy 810 700",
            "Operating income rose faster than revenue because of operating leverage in our manufacturing network.",
        ],
        [
            "Risk Factors",
            "Supply chain disruption is the most significant risk facing the company. A shortage of semiconductor components "
            "could delay production and harm customer relationships. We rely on a limited number of suppliers for certain "
            "critical components.",
            "Currency fluctuations affect reported earnings because approximately half of our revenue is generated outside "
            "the United States. A stronger US dollar would reduce reported revenue.",
            "Customer concentration is a further risk. Our five largest customers accounted for 31 percent of revenue in fiscal 2025.",
        ],
        [
            "Cybersecurity and Regulatory Risk",
            "A cyberattack on our manufacturing systems or product software could interrupt operations and expose "
            "confidential customer data. We have invested in network segmentation and employee training to reduce this risk.",
            "Changes in environmental regulation may increase compliance costs at our manufacturing sites. New product safety "
            "rules in the European Union could require redesign of certain sensor lines.",
            "Competition from new entrants offering lower priced sensors may put pressure on our margins.",
        ],
        [
            "Liquidity and Capital Resources",
            "At the end of fiscal 2025 cash and cash equivalents were 1,120 million dollars. Total debt was 1,450 million "
            "dollars, consisting mainly of senior notes maturing between 2028 and 2032.",
            "Capital expenditure in fiscal 2025 was 265 million dollars, mainly for the new Vietnam facility. The Board "
            "approved a dividend of 0.62 dollars per share.",
        ],
        [
            "Outlook",
            "Management expects continued growth in fiscal 2026 supported by new product launches and expansion in Asia. "
            "The company guides to revenue of between 4,550 and 4,700 million dollars for fiscal 2026.",
            "Capital expenditure in fiscal 2026 is expected to be approximately 240 million dollars.",
        ],
        [
            "Corporate Governance",
            "The Board of Directors has nine members, of whom six are independent non-executive directors. The Audit Committee "
            "met five times during fiscal 2025.",
            "The company has been headquartered in Rotterdam since its founding in 1987.",
        ],
    ],
)

FY2024 = SampleReport(
    filename="Helios_Dynamics_Annual_Report_FY2024.pdf",
    title="Helios Dynamics plc Annual Report FY2024",
    header="Helios Dynamics plc | Annual Report FY2024",
    pages=[
        [
            "Business Overview",
            "Helios Dynamics designs and manufactures industrial sensors and control systems for the industrial automation, "
            "automotive and energy sectors. At the end of fiscal 2024 the company employed 8,400 people and operated "
            "11 manufacturing facilities across Europe and Asia.",
            "Our strategy centres on predictive maintenance products that reduce unplanned downtime for customers.",
            DISCLAIMER,
        ],
        [
            "Financial Highlights",
            "The table below summarises the key financial results in millions of US dollars, except per share data.",
            "Metric FY2024 FY2023",
            "Revenue 3,650 3,120",
            "Gross profit 1,424 1,186",
            "Operating income 548 449",
            "Net income 440 371",
            "Diluted EPS 1.76 1.48",
            "Free cash flow 310 255",
        ],
        [
            "Management Discussion and Analysis",
            "Revenue increased during fiscal 2024, driven by demand for sensors in the automotive segment. Gross margin "
            "improved as a result of better pricing and lower component costs.",
            "Revenue by segment is shown below in millions of US dollars.",
            "Segment FY2024 FY2023",
            "Industrial 1,700 1,500",
            "Automotive 1,250 1,030",
            "Energy 700 590",
        ],
        [
            "Risk Factors",
            "Supply chain disruption is the most significant risk facing the company. A shortage of semiconductor components "
            "could delay production. We rely on a limited number of suppliers for certain critical components.",
            "Currency fluctuations affect reported earnings because approximately half of our revenue is generated outside "
            "the United States.",
        ],
        [
            "Liquidity and Capital Resources",
            "At the end of fiscal 2024 cash and cash equivalents were 940 million dollars. Total debt was 1,380 million dollars.",
            "Capital expenditure in fiscal 2024 was 210 million dollars.",
        ],
        [
            "Outlook",
            "Management expects continued growth in fiscal 2025 supported by new product launches. The company guides to "
            "revenue of between 4,000 and 4,250 million dollars for fiscal 2025.",
        ],
    ],
)

REPORTS = [FY2025, FY2024]


def build_pdf(report: SampleReport) -> bytes:
    """Render a report as a real PDF. `invariant=1` makes the bytes reproducible (no timestamp / random id)."""
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4, invariant=1)
    pdf.setTitle(report.title)
    pdf.setAuthor("Helios Dynamics Investor Relations (fictional)")
    for number, lines in enumerate(report.pages, start=1):
        pdf.setFont("Helvetica", 9)
        pdf.drawString(50, 810, report.header)
        pdf.drawString(280, 30, f"Page {number}")
        y = 770
        for line in lines:
            heading = len(line.split()) <= 6 and not line.endswith(".") and not any(c.isdigit() for c in line)
            pdf.setFont("Helvetica-Bold" if heading else "Helvetica", 13 if heading else 10)
            for wrapped in textwrap.wrap(line, width=95) or [""]:
                pdf.drawString(50, y, wrapped)
                y -= 15
            y -= 6
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def write_corpus(directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for report in REPORTS:
        path = directory / report.filename
        path.write_bytes(build_pdf(report))
        paths.append(path)
    return paths
