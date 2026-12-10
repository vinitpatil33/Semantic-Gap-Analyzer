"""Evidence-based semantic gap analysis engine combining FAISS retrieval, discrepancy cues, and Ollama."""

from datetime import datetime
import re
from typing import Callable, Dict, List, Optional, Set, Tuple

from config import (
    ALL_SEVERITIES,
    ALL_STATUSES,
    AnalysisConfig,
    SEVERITY_CRITICAL,
    SEVERITY_HIGH,
    SEVERITY_INFO,
    SEVERITY_LOW,
    SEVERITY_MEDIUM,
    STATUS_ADDITIONAL,
    STATUS_CONFLICTING,
    STATUS_COVERED,
    STATUS_MISSING,
    STATUS_PARTIAL,
)
from src.chunker import chunk_documents
from src.embedder import SemanticMatcher
from src.models import (
    AnalysisReport,
    AnalysisSummary,
    DocumentChunk,
    EvidenceMatch,
    ExtractedDocument,
    GapFinding,
)
from src.ollama_client import OllamaClient

ProgressCallback = Optional[Callable[[float, str], None]]

# Regexes for deterministic evidence verification cues
METRIC_UNIT_RE = re.compile(
    r"\b\d+(?:\.\d+)?[\s-]*(?:%|percent|ms|millisecond|milliseconds|sec|second|seconds|"
    r"min|minute|minutes|hr|hrs|hour|hours|day|days|week|weeks|month|months|year|years|"
    r"gb|tb|mb|kbps|mbps|gbps|bit|bits)\b",
    re.IGNORECASE,
)
STANDARD_RE = re.compile(
    r"\b(?:SOC\s*2(?:\s*Type\s*I{1,2})?|ISO\s*27001|ISO\s*27017|HIPAA|GDPR|CCPA|PCI[- ]DSS|"
    r"FedRAMP|NIST|WCAG\s*2\.[012]|SAML\s*2\.0|OAuth\s*2\.0|OIDC|RBAC|MFA|SSO|AES[- ]?256|"
    r"TLS\s*1\.[23]|SHA[- ]?256|SIEM|RPO|RTO|SLA)\b",
    re.IGNORECASE,
)
NEGATION_CUES_RE = re.compile(
    r"\b(?:not supported|unsupported|cannot|will not|does not|prohibited|forbidden|"
    r"never|no longer|excluded|out of scope|roadmap|planned for|not available|manual only)\b",
    re.IGNORECASE,
)
MANDATORY_RE = re.compile(r"\b(?:must|shall|required|mandatory|strictly)\b", re.IGNORECASE)
PROHIBITION_RE = re.compile(r"\b(?:must not|shall not|prohibited|never|no third[- ]party)\b", re.IGNORECASE)


def extract_deterministic_cues(
    requirement_text: str,
    evidence: List[EvidenceMatch],
) -> List[str]:
    """Identify objective numeric, standard, and polarity discrepancies between requirement and evidence."""
    cues: List[str] = []
    if not evidence:
        cues.append("No company evidence chunks retrieved above minimum vector match.")
        return cues

    top_ev_text = " ".join(m.text for m in evidence[:2])

    # 1. Numeric / SLA / duration comparisons
    req_metrics = {m.group(0).lower().strip() for m in METRIC_UNIT_RE.finditer(requirement_text)}
    ev_metrics = {m.group(0).lower().strip() for m in METRIC_UNIT_RE.finditer(top_ev_text)}
    if req_metrics and ev_metrics:
        unmatched_req = sorted(req_metrics - ev_metrics)
        if unmatched_req:
            cues.append(
                f"Metric/SLA difference: client specifies {sorted(req_metrics)} "
                f"while company evidence mentions {sorted(ev_metrics)}."
            )
    elif req_metrics and not ev_metrics:
        cues.append(
            f"Missing quantitative commitment: client specifies {sorted(req_metrics)}, "
            "which is absent from top company evidence."
        )

    # 2. Compliance standards & security protocols
    req_standards = {re.sub(r"\s+", " ", s.group(0).upper()) for s in STANDARD_RE.finditer(requirement_text)}
    ev_standards = {re.sub(r"\s+", " ", s.group(0).upper()) for s in STANDARD_RE.finditer(top_ev_text)}
    missing_standards = sorted(req_standards - ev_standards)
    if missing_standards:
        cues.append(
            f"Referenced standard/capability not found in top evidence: {', '.join(missing_standards)}."
        )

    # 3. Negation / limitation / roadmap markers in company evidence
    neg_hits = sorted({m.group(0).lower() for m in NEGATION_CUES_RE.finditer(top_ev_text)})
    if neg_hits:
        cues.append(f"Company evidence contains limitation/negation cue(s): {', '.join(neg_hits)}.")

    # 4. Prohibition in client requirement vs affirmative or ambiguous company statement
    if PROHIBITION_RE.search(requirement_text):
        cues.append("Client requirement contains a strict prohibition ('must not' / 'prohibited' / 'never').")

    return cues


def _heuristic_evaluate_requirement(
    client_chunk: DocumentChunk,
    evidence: List[EvidenceMatch],
    cues: List[str],
    config: AnalysisConfig,
) -> Dict[str, object]:
    """Deterministic + semantic similarity evaluation used ONLY when Ollama is explicitly disabled."""
    max_sim = evidence[0].similarity if evidence else 0.0
    top_text = evidence[0].text if evidence else ""

    has_negation_conflict = any("limitation/negation" in c for c in cues)
    has_metric_diff = any("Metric/SLA difference" in c for c in cues)
    has_missing_metric = any("Missing quantitative commitment" in c for c in cues)
    has_missing_std = any("Referenced standard/capability not found" in c for c in cues)

    if max_sim < config.partial_threshold or not evidence:
        classification = STATUS_MISSING
        severity = SEVERITY_HIGH if MANDATORY_RE.search(client_chunk.text) else SEVERITY_MEDIUM
        explanation = (
            f"No company documentation excerpt matched closely (max cosine similarity: {max_sim:.2f}, "
            f"below threshold {config.partial_threshold:.2f})."
        )
        action = (
            "Add explicit documentation and operational commitments covering this client requirement."
        )
    elif has_negation_conflict or (has_metric_diff and max_sim >= config.partial_threshold):
        classification = STATUS_CONFLICTING
        severity = SEVERITY_CRITICAL if PROHIBITION_RE.search(client_chunk.text) else SEVERITY_HIGH
        explanation = (
            f"Top company evidence (similarity {max_sim:.2f}) indicates a potential conflict: "
            + " ".join(cues)
        )
        action = (
            "Reconcile conflicting metrics, limitations, or policy terms with the client requirement."
        )
    elif max_sim >= config.covered_threshold and not (has_missing_metric or has_missing_std):
        classification = STATUS_COVERED
        severity = SEVERITY_LOW
        explanation = (
            f"Company documentation strongly aligns with the client requirement "
            f"(cosine similarity {max_sim:.2f}) with no detected metric or standard omissions."
        )
        action = "No corrective action needed; verify evidence excerpt during final sign-off."
    else:
        classification = STATUS_PARTIAL
        severity = SEVERITY_MEDIUM
        cue_detail = f" Discrepancy cues: {' '.join(cues)}" if cues else ""
        explanation = (
            f"Company documentation shows moderate semantic overlap (similarity {max_sim:.2f}) "
            f"but may omit specific constraints or standards.{cue_detail}"
        )
        action = (
            "Expand company documentation to explicitly confirm all quantitative SLAs, scope, and standards."
        )

    excerpts = [f"{m.doc_name} ({m.location_label}): \"{m.text[:220]}\"" for m in evidence[:2]]
    if not excerpts and top_text:
        excerpts = [top_text[:220]]

    return {
        "classification": classification,
        "severity": severity,
        "matched_excerpts": excerpts,
        "explanation": explanation,
        "recommended_action": action,
    }


def _heuristic_executive_summary(
    company_docs: List[str],
    client_docs: List[str],
    metrics: Dict[str, object],
) -> str:
    return (
        f"Semantic-only analysis compared {metrics['total_client_requirements']} client requirement(s) "
        f"from {', '.join(client_docs)} against {metrics['total_company_clauses']} clause(s) from "
        f"{', '.join(company_docs)} using all-MiniLM-L6-v2 embeddings and FAISS cosine matching. "
        f"Strict coverage is {metrics['strict_coverage_pct']}% (weighted coverage: {metrics['weighted_coverage_pct']}%), "
        f"with {metrics['missing_count']} missing, {metrics['partially_covered_count']} partially covered, "
        f"{metrics['conflicting_count']} conflicting, and {metrics['additional_count']} additional company clause(s). "
        f"Enable local Ollama LLM mode for deep natural-language reasoning and tailored remediation guidance."
    )


def _notify(cb: ProgressCallback, pct: float, msg: str) -> None:
    if cb is not None:
        cb(min(1.0, max(0.0, pct)), msg)


def run_gap_analysis(
    company_docs: List[ExtractedDocument],
    client_docs: List[ExtractedDocument],
    config: AnalysisConfig,
    matcher: Optional[SemanticMatcher] = None,
    progress_callback: ProgressCallback = None,
) -> AnalysisReport:
    """Execute the full end-to-end semantic gap analysis pipeline."""
    if not company_docs:
        raise ValueError("At least one valid company document is required.")
    if not client_docs:
        raise ValueError("At least one valid client document is required.")

    _notify(progress_callback, 0.05, "Chunking company and client documents...")
    company_chunks = chunk_documents(
        company_docs,
        max_chunk_chars=config.max_chunk_chars,
        min_chunk_chars=config.min_chunk_chars,
        overlap_chars=config.chunk_overlap_chars,
    )
    client_chunks = chunk_documents(
        client_docs,
        max_chunk_chars=config.max_chunk_chars,
        min_chunk_chars=config.min_chunk_chars,
        overlap_chars=config.chunk_overlap_chars,
    )

    if not company_chunks:
        raise ValueError("No analyzable chunks could be extracted from company documents.")
    if not client_chunks:
        raise ValueError("No analyzable chunks could be extracted from client documents.")

    _notify(progress_callback, 0.15, "Loading embedding model and generating semantic vectors...")
    semantic_matcher = matcher or SemanticMatcher()
    company_vectors = semantic_matcher.encode_chunks(company_chunks)
    client_vectors = semantic_matcher.encode_chunks(client_chunks)

    _notify(progress_callback, 0.25, "Indexing vectors in FAISS and retrieving evidence...")
    client_to_company = semantic_matcher.retrieve_matches(
        query_chunks=client_chunks,
        corpus_chunks=company_chunks,
        top_k=config.top_k_evidence,
        query_vectors=client_vectors,
        corpus_vectors=company_vectors,
    )
    company_to_client = semantic_matcher.retrieve_matches(
        query_chunks=company_chunks,
        corpus_chunks=client_chunks,
        top_k=2,
        query_vectors=company_vectors,
        corpus_vectors=client_vectors,
    )

    ollama_client: Optional[OllamaClient] = None
    if config.use_ollama:
        ollama_client = OllamaClient(
            base_url=config.ollama_url,
            model=config.ollama_model,
            timeout_seconds=config.ollama_timeout_seconds,
        )

    findings: List[GapFinding] = []
    matched_company_ids: Set[str] = set()

    total_client = len(client_to_company)
    for idx, (c_chunk, evidence) in enumerate(client_to_company):
        progress = 0.28 + 0.50 * ((idx + 1) / max(1, total_client))
        engine_label = f"Ollama ({config.ollama_model})" if ollama_client else "Semantic Heuristic"
        _notify(
            progress_callback,
            progress,
            f"Evaluating requirement {idx + 1}/{total_client} via {engine_label}...",
        )

        max_sim = evidence[0].similarity if evidence else 0.0
        if evidence and max_sim >= config.partial_threshold:
            matched_company_ids.add(evidence[0].chunk_id)

        cues = extract_deterministic_cues(c_chunk.text, evidence)

        if ollama_client is not None:
            result = ollama_client.evaluate_requirement(c_chunk, evidence, cues)
            engine_used = "ollama"
        else:
            result = _heuristic_evaluate_requirement(c_chunk, evidence, cues, config)
            engine_used = "semantic_heuristic"

        findings.append(
            GapFinding(
                finding_id=f"GAP-{idx + 1:03d}",
                direction="client_vs_company",
                source_doc=c_chunk.doc_name,
                source_location=c_chunk.location_label,
                source_section=c_chunk.section_title,
                requirement_ref=c_chunk.requirement_ref,
                requirement_text=c_chunk.text,
                classification=str(result["classification"]),
                severity=str(result["severity"]),
                max_similarity=max_sim,
                evidence_matches=evidence,
                matched_excerpts=list(result["matched_excerpts"]),
                deterministic_cues=cues,
                explanation=str(result["explanation"]),
                recommended_action=str(result["recommended_action"]),
                analysis_engine=engine_used,
            )
        )

    # Identify Additional company capabilities/clauses not aligned with client requirements
    additional_candidates: List[Tuple[DocumentChunk, List[EvidenceMatch]]] = []
    for co_chunk, nearest_client in company_to_client:
        max_client_sim = nearest_client[0].similarity if nearest_client else 0.0
        if (
            co_chunk.chunk_id not in matched_company_ids
            and max_client_sim < config.additional_threshold
        ):
            additional_candidates.append((co_chunk, nearest_client))

    total_add = len(additional_candidates)
    for add_idx, (co_chunk, nearest_client) in enumerate(additional_candidates):
        progress = 0.80 + 0.12 * ((add_idx + 1) / max(1, total_add))
        _notify(
            progress_callback,
            progress,
            f"Evaluating additional company clause {add_idx + 1}/{total_add}...",
        )
        max_sim = nearest_client[0].similarity if nearest_client else 0.0
        if ollama_client is not None:
            add_res = ollama_client.evaluate_additional_clause(co_chunk, nearest_client)
            engine_used = "ollama"
        else:
            add_res = {
                "classification": STATUS_ADDITIONAL,
                "severity": SEVERITY_INFO,
                "explanation": (
                    f"Company clause has low overlap with client requirements (max similarity: {max_sim:.2f}), "
                    "indicating an additional capability or out-of-scope commitment."
                ),
                "recommended_action": (
                    "Review with stakeholders whether to highlight as a value-add or exclude from scope."
                ),
            }
            engine_used = "semantic_heuristic"

        findings.append(
            GapFinding(
                finding_id=f"ADD-{add_idx + 1:03d}",
                direction="company_additional",
                source_doc=co_chunk.doc_name,
                source_location=co_chunk.location_label,
                source_section=co_chunk.section_title,
                requirement_ref=co_chunk.requirement_ref,
                requirement_text=co_chunk.text,
                classification=STATUS_ADDITIONAL,
                severity=str(add_res["severity"]),
                max_similarity=max_sim,
                evidence_matches=nearest_client,
                matched_excerpts=[co_chunk.text[:260]],
                deterministic_cues=[],
                explanation=str(add_res["explanation"]),
                recommended_action=str(add_res["recommended_action"]),
                analysis_engine=engine_used,
            )
        )

    # Aggregate summary statistics
    status_counts: Dict[str, int] = {status: 0 for status in ALL_STATUSES}
    severity_counts: Dict[str, int] = {sev: 0 for sev in ALL_SEVERITIES}
    for f in findings:
        status_counts[f.classification] = status_counts.get(f.classification, 0) + 1
        severity_counts[f.severity] = severity_counts.get(f.severity, 0) + 1

    covered_count = status_counts[STATUS_COVERED]
    partial_count = status_counts[STATUS_PARTIAL]
    missing_count = status_counts[STATUS_MISSING]
    conflicting_count = status_counts[STATUS_CONFLICTING]
    additional_count = status_counts[STATUS_ADDITIONAL]

    client_findings = [f for f in findings if f.direction == "client_vs_company"]
    denom = max(1, len(client_findings))
    strict_cov = round((covered_count / denom) * 100.0, 1)
    weighted_cov = round(((covered_count + 0.5 * partial_count) / denom) * 100.0, 1)
    avg_sim = round(
        sum(f.max_similarity for f in client_findings) / denom,
        3,
    )

    company_doc_names = [d.doc_name for d in company_docs]
    client_doc_names = [d.doc_name for d in client_docs]

    metrics_payload = {
        "total_client_requirements": len(client_findings),
        "total_company_clauses": len(company_chunks),
        "covered_count": covered_count,
        "partially_covered_count": partial_count,
        "missing_count": missing_count,
        "conflicting_count": conflicting_count,
        "additional_count": additional_count,
        "strict_coverage_pct": strict_cov,
        "weighted_coverage_pct": weighted_cov,
        "average_similarity": avg_sim,
    }

    _notify(progress_callback, 0.94, "Generating executive summary...")
    if ollama_client is not None:
        exec_summary = ollama_client.generate_executive_summary(
            company_docs=company_doc_names,
            client_docs=client_doc_names,
            metrics=metrics_payload,
            findings=findings,
        )
        mode_label = f"AI Evidence-Based Analysis (Ollama: {config.ollama_model})"
        model_label = config.ollama_model
    else:
        exec_summary = _heuristic_executive_summary(
            company_docs=company_doc_names,
            client_docs=client_doc_names,
            metrics=metrics_payload,
        )
        mode_label = "Semantic-Only Mode (all-MiniLM-L6-v2 + Deterministic Cues)"
        model_label = "None (Ollama disabled)"

    summary = AnalysisSummary(
        total_client_requirements=len(client_findings),
        total_company_clauses=len(company_chunks),
        covered_count=covered_count,
        partially_covered_count=partial_count,
        missing_count=missing_count,
        conflicting_count=conflicting_count,
        additional_count=additional_count,
        strict_coverage_pct=strict_cov,
        weighted_coverage_pct=weighted_cov,
        average_similarity=avg_sim,
        executive_summary=exec_summary,
        model_used=model_label,
        analysis_mode=mode_label,
        company_documents=company_doc_names,
        client_documents=client_doc_names,
        status_counts=status_counts,
        severity_counts=severity_counts,
    )

    _notify(progress_callback, 1.0, "Analysis complete.")
    return AnalysisReport(
        summary=summary,
        findings=findings,
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
