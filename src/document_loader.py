"""Document extraction and validation for PDF, DOCX, and TXT files."""

from pathlib import Path
from typing import BinaryIO, Union

import docx  # python-docx
import pymupdf  # PyMuPDF

from config import SUPPORTED_EXTENSIONS
from src.models import DocumentSection, ExtractedDocument


class DocumentLoadError(Exception):
    """Raised when an uploaded or local document cannot be parsed or validated."""


def _validate_extension(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DocumentLoadError(
            f"Unsupported file format '{ext or 'none'}' for '{filename}'. "
            f"Supported formats: {supported}."
        )
    return ext


def _read_bytes(source: Union[Path, str, BinaryIO, bytes]) -> tuple[str, bytes]:
    """Normalize Path, file-like upload object, or bytes into (filename, raw_bytes)."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists() or not path.is_file():
            raise DocumentLoadError(f"File not found: {path}")
        raw = path.read_bytes()
        return path.name, raw

    if hasattr(source, "read"):
        filename = getattr(source, "name", "uploaded_document")
        if hasattr(source, "seek"):
            source.seek(0)
        raw = source.read()
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        return filename, raw

    if isinstance(source, (bytes, bytearray)):
        return "document.txt", bytes(source)

    raise DocumentLoadError("Invalid document input type.")


def _extract_pdf(raw: bytes, doc_name: str, doc_side: str) -> ExtractedDocument:
    sections: list[DocumentSection] = []
    try:
        pdf_doc = pymupdf.open(stream=raw, filetype="pdf")
    except Exception as exc:
        raise DocumentLoadError(f"Failed to open PDF '{doc_name}': {exc}") from exc

    try:
        page_count = len(pdf_doc)
        if page_count == 0:
            raise DocumentLoadError(f"PDF '{doc_name}' contains no pages.")

        total_chars = 0
        for page_idx in range(page_count):
            page = pdf_doc.load_page(page_idx)
            text = page.get_text("text") or ""
            cleaned = text.strip()
            if cleaned:
                total_chars += len(cleaned)
                sections.append(
                    DocumentSection(
                        doc_name=doc_name,
                        doc_side=doc_side,
                        text=cleaned,
                        location_label=f"Page {page_idx + 1}",
                        file_type=".pdf",
                    )
                )
    finally:
        pdf_doc.close()

    if not sections:
        raise DocumentLoadError(
            f"PDF '{doc_name}' contains no extractable text (it may be scanned/image-only)."
        )

    return ExtractedDocument(
        doc_name=doc_name,
        doc_side=doc_side,
        file_type=".pdf",
        sections=sections,
        total_chars=total_chars,
        unit_count=page_count,
    )


def _extract_docx(raw: bytes, doc_name: str, doc_side: str) -> ExtractedDocument:
    from io import BytesIO

    try:
        document = docx.Document(BytesIO(raw))
    except Exception as exc:
        raise DocumentLoadError(f"Failed to open DOCX '{doc_name}': {exc}") from exc

    blocks: list[str] = []
    para_count = 0

    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        para_count += 1
        style_name = (para.style.name or "").lower() if para.style else ""
        if "heading" in style_name and not text.endswith(":"):
            blocks.append(f"## {text}")
        else:
            blocks.append(text)

    # Also extract table rows as structured requirement lines so tabular specs aren't lost
    table_count = 0
    for table in document.tables:
        table_count += 1
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            non_empty = [c for c in cells if c]
            if non_empty:
                blocks.append(" | ".join(non_empty))

    combined = "\n".join(blocks).strip()
    if not combined:
        raise DocumentLoadError(f"DOCX '{doc_name}' contains no extractable text.")

    section = DocumentSection(
        doc_name=doc_name,
        doc_side=doc_side,
        text=combined,
        location_label=f"Body ({para_count} paragraphs, {table_count} tables)",
        file_type=".docx",
    )

    return ExtractedDocument(
        doc_name=doc_name,
        doc_side=doc_side,
        file_type=".docx",
        sections=[section],
        total_chars=len(combined),
        unit_count=para_count + table_count,
    )


def _decode_text_bytes(raw: bytes, doc_name: str) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentLoadError(f"Unable to decode text file '{doc_name}' with standard encodings.")


def _extract_txt(raw: bytes, doc_name: str, doc_side: str) -> ExtractedDocument:
    decoded = _decode_text_bytes(raw, doc_name)
    cleaned = decoded.strip()
    if not cleaned:
        raise DocumentLoadError(f"Text file '{doc_name}' is empty.")

    line_count = len([ln for ln in cleaned.splitlines() if ln.strip()])
    section = DocumentSection(
        doc_name=doc_name,
        doc_side=doc_side,
        text=cleaned,
        location_label=f"Document ({line_count} lines)",
        file_type=".txt",
    )
    return ExtractedDocument(
        doc_name=doc_name,
        doc_side=doc_side,
        file_type=".txt",
        sections=[section],
        total_chars=len(cleaned),
        unit_count=line_count,
    )


def load_document(
    source: Union[Path, str, BinaryIO, bytes],
    doc_side: str,
    filename_override: str | None = None,
) -> ExtractedDocument:
    """Load and validate a PDF, DOCX, or TXT document from a path or uploaded stream.

    Args:
        source: Local file path, Streamlit UploadedFile/file-like stream, or raw bytes.
        doc_side: Logical side identifier ("company" or "client").
        filename_override: Explicit filename when passing raw bytes or custom streams.

    Returns:
        ExtractedDocument containing cleaned text sections and provenance metadata.
    """
    if doc_side not in {"company", "client"}:
        raise ValueError("doc_side must be 'company' or 'client'.")

    doc_name, raw = _read_bytes(source)
    if filename_override:
        doc_name = filename_override

    if not raw or len(raw.strip()) == 0:
        raise DocumentLoadError(f"File '{doc_name}' is empty (0 bytes).")

    ext = _validate_extension(doc_name)

    if ext == ".pdf":
        return _extract_pdf(raw, doc_name, doc_side)
    if ext == ".docx":
        return _extract_docx(raw, doc_name, doc_side)
    return _extract_txt(raw, doc_name, doc_side)
