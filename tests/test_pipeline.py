"""Unit and integration tests for Semantic Gap Analyzer."""

from io import BytesIO
from pathlib import Path

import docx
import pymupdf
import pytest

from config import (
    AnalysisConfig,
    SAMPLE_DOCS_DIR,
    STATUS_ADDITIONAL,
    STATUS_CONFLICTING,
    STATUS_COVERED,
    STATUS_MISSING,
    STATUS_PARTIAL,
)
from src.chunker import chunk_documents
from src.document_loader import DocumentLoadError, load_document
from src.gap_analyzer import extract_deterministic_cues, run_gap_analysis
from src.models import EvidenceMatch
from src.ollama_client import OllamaError, _extract_json_object
from src.pdf_report import generate_pdf_report


def test_load_txt_document(tmp_path: Path) -> None:
    sample = tmp_path / "req.txt"
    sample.write_text("REQ-01: Must encrypt data at rest with AES-256.", encoding="utf-8")
    doc = load_document(sample, doc_side="client")
    assert doc.doc_name == "req.txt"
    assert doc.file_type == ".txt"
    assert "AES-256" in doc.sections[0].text


def test_load_docx_with_paragraphs_and_table(tmp_path: Path) -> None:
    docx_path = tmp_path / "company_policy.docx"
    document = docx.Document()
    document.add_heading("Security Controls", level=1)
    document.add_paragraph("CO-01: Data at rest is encrypted using AES-256.")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "SLA"
    table.cell(0, 1).text = "99.9% monthly uptime"
    document.save(docx_path)

    doc = load_document(docx_path, doc_side="company")
    assert doc.file_type == ".docx"
    assert "AES-256" in doc.sections[0].text
    assert "99.9% monthly uptime" in doc.sections[0].text


def test_load_pdf_document(tmp_path: Path) -> None:
    pdf_path = tmp_path / "client_spec.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "REQ-01: SAML 2.0 Single Sign-On must be supported.")
    pdf.save(pdf_path)
    pdf.close()

    doc = load_document(pdf_path, doc_side="client")
    assert doc.file_type == ".pdf"
    assert doc.unit_count == 1
    assert "SAML 2.0" in doc.sections[0].text


def test_invalid_and_empty_documents_raise(tmp_path: Path) -> None:
    bad_ext = tmp_path / "notes.md"
    bad_ext.write_text("hello", encoding="utf-8")
    with pytest.raises(DocumentLoadError):
        load_document(bad_ext, doc_side="client")

    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("   \n ", encoding="utf-8")
    with pytest.raises(DocumentLoadError):
        load_document(empty_file, doc_side="company")


def test_chunk_documents_preserves_sections_and_ids() -> None:
    client_doc = load_document(SAMPLE_DOCS_DIR / "client_rfp_requirements.txt", doc_side="client")
    chunks = chunk_documents([client_doc])
    assert len(chunks) == 10
    refs = {c.requirement_ref for c in chunks}
    assert "REQ-01" in refs
    assert "REQ-10" in refs
    assert any("Data Residency" in c.section_title for c in chunks)


def test_extract_deterministic_cues_detects_sla_and_standard_gaps() -> None:
    evidence = [
        EvidenceMatch(
            chunk_id="CO-06",
            doc_name="company.txt",
            section_title="Support",
            location_label="Document",
            text="CO-06: Severity 1 incidents receive a 2-hour response SLA.",
            similarity=0.78,
        )
    ]
    cues = extract_deterministic_cues(
        "REQ-06: Critical Severity 1 incidents must receive a 15 minutes response and SOC 2 compliance.",
        evidence,
    )
    joined = " ".join(cues)
    assert "Metric/SLA difference" in joined
    assert "SOC 2" in joined


def test_extract_json_object_handles_markdown_fences() -> None:
    raw = '```json\n{"classification": "Covered", "severity": "Low"}\n```'
    parsed = _extract_json_object(raw)
    assert parsed["classification"] == "Covered"

    with pytest.raises(OllamaError):
        _extract_json_object("Not JSON at all")


def test_end_to_end_sample_pipeline_and_pdf_export() -> None:
    company_doc = load_document(
        SAMPLE_DOCS_DIR / "company_platform_and_security_spec.txt", doc_side="company"
    )
    client_doc = load_document(
        SAMPLE_DOCS_DIR / "client_rfp_requirements.txt", doc_side="client"
    )
    config = AnalysisConfig(use_ollama=False)
    report = run_gap_analysis([company_doc], [client_doc], config=config)

    assert report.summary.total_client_requirements == 10
    assert report.summary.total_company_clauses == 10
    statuses = {f.classification for f in report.findings}
    # Verify real semantic + heuristic analysis distinguishes multiple categories
    assert STATUS_COVERED in statuses
    assert STATUS_CONFLICTING in statuses or STATUS_PARTIAL in statuses
    assert STATUS_MISSING in statuses or STATUS_ADDITIONAL in statuses

    pdf_bytes = generate_pdf_report(report)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 3000
