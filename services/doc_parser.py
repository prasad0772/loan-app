"""In-memory PDF/OCR salary-slip & bank-statement parser with optional Tesseract fallback."""

from __future__ import annotations

import importlib
import io
import re
import shutil
from typing import Any

from pypdf import PdfReader

PAN_PAT = re.compile(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b")
ANNUAL_INC_PAT = re.compile(
    r"(?:annual|gross\s+annual|yearly)\s+(?:income|salary|ctc)[:\s]*(?:INR|Rs\.?|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
    re.IGNORECASE,
)
MONTHLY_INC_PAT = re.compile(
    r"(?:monthly\s+(?:gross|net|income|salary)|gross\s+earnings|net\s+pay)[:\s]*(?:INR|Rs\.?|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
    re.IGNORECASE,
)
SAVINGS_PAT = re.compile(
    r"(?:closing\s+balance|bank\s+balance|liquid\s+savings|available\s+balance)[:\s]*(?:INR|Rs\.?|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
    re.IGNORECASE,
)
EMI_PAT = re.compile(
    r"(?:existing\s+emi|loan\s+emi|monthly\s+emi)[:\s]*(?:INR|Rs\.?|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
    re.IGNORECASE,
)
OTHER_DEBT_PAT = re.compile(
    r"(?:other\s+(?:monthly\s+)?(?:debt|obligations)|credit\s+card\s+min)[:\s]*(?:INR|Rs\.?|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
    re.IGNORECASE,
)
EMP_YEARS_PAT = re.compile(r"(?:experience|tenure|service)[:\s]*(\d{1,2}(?:\.\d)?)\s*(?:yrs?|years?)", re.IGNORECASE)


def _clean_amount(raw: str) -> float | None:
    try:
        val = float(raw.replace(",", "").strip())
        return val if val >= 0 else None
    except ValueError:
        return None


def ocr_available() -> bool:
    """True when system Tesseract binary plus Python OCR packages are all present."""
    if shutil.which("tesseract") is None:
        return False
    try:
        importlib.import_module("pytesseract")
        importlib.import_module("pdf2image")
        return True
    except ImportError:
        return False


def _extract_text_via_ocr(pdf_bytes: bytes) -> str:
    """Run optional pdf2image + pytesseract extraction on up to 3 scanned pages."""
    pdf2image = importlib.import_module("pdf2image")
    pytesseract = importlib.import_module("pytesseract")
    images = pdf2image.convert_from_bytes(pdf_bytes, first_page=1, last_page=3, dpi=200)
    return "\n".join(pytesseract.image_to_string(img) or "" for img in images)


def _extract_fields_from_text(full_text: str) -> dict[str, Any]:
    extracted: dict[str, Any] = {}
    pan_match = PAN_PAT.search(full_text.upper())
    if pan_match:
        extracted["pan"] = pan_match.group(1)

    ann_match = ANNUAL_INC_PAT.search(full_text)
    mon_match = MONTHLY_INC_PAT.search(full_text)
    if ann_match:
        val = _clean_amount(ann_match.group(1))
        if val and val >= 100_000:
            extracted["annual_inc"] = round(val, 0)
    elif mon_match:
        val = _clean_amount(mon_match.group(1))
        if val and val >= 8_000:
            extracted["annual_inc"] = round(val * 12.0, 0)

    sav_match = SAVINGS_PAT.search(full_text)
    if sav_match:
        val = _clean_amount(sav_match.group(1))
        if val is not None:
            extracted["savings"] = round(val, 0)

    emi_match = EMI_PAT.search(full_text)
    if emi_match:
        val = _clean_amount(emi_match.group(1))
        if val and val > 0:
            extracted["has_existing_loan"] = "yes"
            extracted["existing_loan_emi"] = round(val, 0)

    debt_match = OTHER_DEBT_PAT.search(full_text)
    if debt_match:
        val = _clean_amount(debt_match.group(1))
        if val is not None:
            extracted["monthly_debt"] = round(val, 0)

    emp_match = EMP_YEARS_PAT.search(full_text)
    if emp_match:
        val = _clean_amount(emp_match.group(1))
        if val is not None and val <= 33:
            extracted["emp_length"] = round(val, 1)

    return extracted


def extract_fields_from_pdf(pdf_bytes: bytes) -> dict[str, Any]:
    """Parse digital PDF bytes in memory (never written to disk), falling back to OCR when installed."""
    if not pdf_bytes or not pdf_bytes.startswith(b"%PDF"):
        raise ValueError("Uploaded file is not a valid PDF document.")
    if len(pdf_bytes) > 5 * 1024 * 1024:
        raise ValueError("PDF file exceeds the 5 MB limit.")

    reader = PdfReader(io.BytesIO(pdf_bytes))
    chunks: list[str] = []
    for page in reader.pages[:5]:
        txt = page.extract_text() or ""
        if txt:
            chunks.append(txt)
    full_text = "\n".join(chunks)

    ocr_used = False
    warnings: list[str] = []
    if not full_text.strip():
        if ocr_available():
            try:
                full_text = _extract_text_via_ocr(pdf_bytes)
                ocr_used = True
            except Exception as exc:
                warnings.append(f"Scanned PDF OCR attempt failed: {exc}")
        else:
            warnings.append(
                "No selectable text found. Install Tesseract OCR plus `pytesseract` and `pdf2image` to parse scanned PDFs."
            )
        if not full_text.strip():
            return {
                "extracted": {},
                "warnings": warnings,
                "ocr_available": ocr_available(),
                "ocr_used": ocr_used,
                "preview": "",
            }

    extracted = _extract_fields_from_text(full_text)
    if not extracted:
        warnings.append("PDF text extracted, but no recognized salary/balance fields matched.")

    return {
        "extracted": extracted,
        "warnings": warnings,
        "ocr_available": ocr_available(),
        "ocr_used": ocr_used,
        "preview": full_text[:400],
    }
