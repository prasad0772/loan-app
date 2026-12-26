"""Generate two synthetic digital salary-slip PDFs for testing PDF/OCR form autofill."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def make_slip(out_path: Path, name: str, pan: str, annual_inc: int, balance: int, emi: int, exp: float) -> None:
    c = canvas.Canvas(str(out_path), pagesize=A4)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, 780, "SYNTHETIC SALARY & BANK SUMMARY (DEMO ONLY)")
    c.setFont("Helvetica", 12)
    lines = [
        f"Employee Name: {name}",
        f"PAN: {pan}",
        f"Annual Income: INR {annual_inc:,}",
        f"Monthly Gross Salary: INR {annual_inc // 12:,}",
        f"Closing Balance: INR {balance:,}",
        f"Existing EMI: INR {emi:,}",
        "Other Monthly Debt: INR 5,000",
        f"Experience: {exp} years",
    ]
    y = 735
    for line in lines:
        c.drawString(50, y, line)
        y -= 28
    c.setFont("Helvetica-Oblique", 9)
    c.drawString(50, y - 20, "Generated synthetically by CrediLens for academic demo verification.")
    c.save()


if __name__ == "__main__":
    out_dir = Path("data/sample_docs")
    out_dir.mkdir(parents=True, exist_ok=True)
    make_slip(out_dir / "sample_salary_strong.pdf", "Rohan Sharma", "QWERT1357P", 1_100_000, 480_000, 0, 8.0)
    make_slip(out_dir / "sample_salary_existing_loan.pdf", "Priya Nair", "ABCDE1234F", 720_000, 165_000, 8_500, 5.5)
    print(f"Created sample PDFs in {out_dir}")
