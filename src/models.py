"""Typed data models for documents, chunks, semantic evidence, and gap findings."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class DocumentSection:
    """Raw extracted text block preserving document provenance."""

    doc_name: str
    doc_side: str  # "company" or "client"
    text: str
    location_label: str  # e.g., "Page 2" or "Paragraphs 1-12"
    file_type: str


@dataclass
class ExtractedDocument:
    """Full document extraction result with validation metadata."""

    doc_name: str
    doc_side: str
    file_type: str
    sections: List[DocumentSection]
    total_chars: int
    unit_count: int  # pages for PDF, paragraphs/tables for DOCX, lines for TXT


@dataclass
class DocumentChunk:
    """Preprocessed, requirement/clause-aware chunk ready for embedding."""

    chunk_id: str
    doc_name: str
    doc_side: str
    section_title: str
    location_label: str
    text: str
    requirement_ref: Optional[str] = None


@dataclass
class EvidenceMatch:
    """A single retrieved evidence chunk with cosine similarity score."""

    chunk_id: str
    doc_name: str
    section_title: str
    location_label: str
    text: str
    similarity: float


@dataclass
class GapFinding:
    """Evidence-backed semantic gap analysis result for a single requirement/clause."""

    finding_id: str
    direction: str  # "client_vs_company" or "company_additional"
    source_doc: str
    source_location: str
    source_section: str
    requirement_ref: Optional[str]
    requirement_text: str
    classification: str  # Covered, Partially Covered, Missing, Conflicting, Additional
    severity: str  # Critical, High, Medium, Low, Info
    max_similarity: float
    evidence_matches: List[EvidenceMatch] = field(default_factory=list)
    matched_excerpts: List[str] = field(default_factory=list)
    deterministic_cues: List[str] = field(default_factory=list)
    explanation: str = ""
    recommended_action: str = ""
    analysis_engine: str = "ollama"  # "ollama" or "semantic_heuristic"


@dataclass
class AnalysisSummary:
    """Aggregated coverage metrics and executive summary for a full run."""

    total_client_requirements: int
    total_company_clauses: int
    covered_count: int
    partially_covered_count: int
    missing_count: int
    conflicting_count: int
    additional_count: int
    strict_coverage_pct: float
    weighted_coverage_pct: float
    average_similarity: float
    executive_summary: str
    model_used: str
    analysis_mode: str
    company_documents: List[str]
    client_documents: List[str]
    status_counts: Dict[str, int] = field(default_factory=dict)
    severity_counts: Dict[str, int] = field(default_factory=dict)


@dataclass
class AnalysisReport:
    """Complete analysis output consumed by the dashboard and PDF exporter."""

    summary: AnalysisSummary
    findings: List[GapFinding]
    generated_at: str
