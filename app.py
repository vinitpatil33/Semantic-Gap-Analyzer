"""Streamlit web application for the Semantic Gap Analyzer."""

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import (
    ALL_SEVERITIES,
    ALL_STATUSES,
    AnalysisConfig,
    DEFAULT_ADDITIONAL_NOVELTY_THRESHOLD,
    DEFAULT_MAX_CHUNK_CHARS,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_SIMILARITY_COVERED_THRESHOLD,
    DEFAULT_SIMILARITY_PARTIAL_THRESHOLD,
    DEFAULT_TOP_K_EVIDENCE,
    EMBEDDING_MODEL_NAME,
    SAMPLE_DOCS_DIR,
    SEVERITY_COLORS,
    STATUS_BG_COLORS,
    STATUS_COLORS,
    STATUS_CONFLICTING,
    STATUS_COVERED,
    STATUS_MISSING,
    STATUS_PARTIAL,
)
from src.document_loader import DocumentLoadError, load_document
from src.embedder import SemanticMatcher
from src.gap_analyzer import run_gap_analysis
from src.models import AnalysisReport, ExtractedDocument, GapFinding
from src.ollama_client import OllamaError, check_ollama_health
from src.pdf_report import generate_pdf_report

st.set_page_config(
    page_title="Semantic Gap Analyzer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .hero-box {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        color: #F8FAFC;
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
        border: 1px solid #334155;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        color: #CBD5E1;
        margin-top: 0.35rem;
        font-size: 0.96rem;
    }
    .badge {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.02em;
    }
    .evidence-card {
        background-color: #F8FAFC;
        border-left: 4px solid #3B82F6;
        padding: 0.7rem 0.9rem;
        border-radius: 6px;
        margin-bottom: 0.5rem;
        font-size: 0.9rem;
        color: #1E293B;
    }
    .summary-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #0F172A;
        padding: 1rem 1.2rem;
        border-radius: 8px;
        color: #0F172A;
        line-height: 1.55;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading SentenceTransformer model (all-MiniLM-L6-v2)...")
def get_semantic_matcher() -> SemanticMatcher:
    """Cache the embedding model across reruns for fast interactive analysis."""
    return SemanticMatcher(model_name=EMBEDDING_MODEL_NAME)


def _init_session_state() -> None:
    defaults = {
        "use_samples": False,
        "sample_company_docs": [],
        "sample_client_docs": [],
        "analysis_report": None,
        "pdf_bytes": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _load_sample_documents() -> Tuple[List[ExtractedDocument], List[ExtractedDocument]]:
    """Load bundled sample company and client documentation for immediate testing."""
    company_files = sorted(SAMPLE_DOCS_DIR.glob("company_*"))
    client_files = sorted(SAMPLE_DOCS_DIR.glob("client_*"))
    if not company_files or not client_files:
        raise DocumentLoadError(
            f"Sample documents not found in {SAMPLE_DOCS_DIR}. "
            "Ensure sample_docs/ contains company_* and client_* files."
        )
    co_docs = [load_document(p, doc_side="company") for p in company_files]
    cl_docs = [load_document(p, doc_side="client") for p in client_files]
    return co_docs, cl_docs


def _badge_html(label: str, fg_color: str, bg_color: str) -> str:
    return (
        f"<span class='badge' style='color:{fg_color};background-color:{bg_color};"
        f"border:1px solid {fg_color}33;'>{label}</span>"
    )


def _render_sidebar() -> AnalysisConfig:
    st.sidebar.header("⚙️ Engine Configuration")

    ollama_url = st.sidebar.text_input("Ollama Base URL", value=DEFAULT_OLLAMA_URL)

    if st.sidebar.button("🔄 Refresh Ollama Status", use_container_width=True):
        st.rerun()

    is_online, installed_models, status_msg = check_ollama_health(ollama_url)
    if is_online and installed_models:
        st.sidebar.success(f"Ollama: {status_msg}")
    elif is_online:
        st.sidebar.warning(status_msg)
    else:
        st.sidebar.error(status_msg)

    analysis_mode = st.sidebar.radio(
        "Comparison Mode",
        options=[
            "AI Evidence-Based (Local Ollama LLM)",
            "Semantic-Only Heuristic (No LLM)",
        ],
        index=0 if (is_online and installed_models) else 1,
        help=(
            "AI mode uses FAISS + all-MiniLM-L6-v2 retrieval followed by local Ollama "
            "reasoning for gap explanations and recommendations. Semantic-Only mode uses "
            "cosine similarity + deterministic discrepancy rules without an LLM."
        ),
    )
    use_ollama = analysis_mode.startswith("AI Evidence-Based")

    selected_model = DEFAULT_OLLAMA_MODEL
    if use_ollama:
        chat_models = [
            m for m in installed_models
            if not any(tag in m.lower() for tag in ("embed", "bge-", "minilm"))
        ] or installed_models
        if chat_models:
            default_idx = 0
            preferred_order = (DEFAULT_OLLAMA_MODEL, "qwen2.5", "llama3", "mistral")
            for pref in preferred_order:
                match_idx = next((i for i, m in enumerate(chat_models) if pref in m.lower()), None)
                if match_idx is not None:
                    default_idx = match_idx
                    break
            selected_model = st.sidebar.selectbox(
                "Ollama Model",
                options=chat_models,
                index=default_idx,
            )
        else:
            selected_model = st.sidebar.text_input(
                "Ollama Model Name",
                value=DEFAULT_OLLAMA_MODEL,
                help="Run 'ollama pull llama3.2' in your terminal first.",
            )
            st.sidebar.info("Pull a local model with: `ollama pull llama3.2`")

    with st.sidebar.expander("Advanced Matching Settings", expanded=False):
        top_k = st.slider("Top-K Evidence Excerpts", min_value=1, max_value=5, value=DEFAULT_TOP_K_EVIDENCE)
        max_chunk = st.slider("Max Chunk Length (chars)", min_value=350, max_value=1200, value=DEFAULT_MAX_CHUNK_CHARS, step=50)
        covered_th = st.slider("Covered Similarity Threshold", min_value=0.50, max_value=0.90, value=DEFAULT_SIMILARITY_COVERED_THRESHOLD, step=0.02)
        partial_th = st.slider("Partial Coverage Threshold", min_value=0.25, max_value=0.70, value=DEFAULT_SIMILARITY_PARTIAL_THRESHOLD, step=0.02)
        additional_th = st.slider("Additional Clause Novelty Threshold", min_value=0.25, max_value=0.70, value=DEFAULT_ADDITIONAL_NOVELTY_THRESHOLD, step=0.02)
        timeout_sec = st.number_input("Ollama Request Timeout (sec)", min_value=30, max_value=600, value=180, step=15)

    return AnalysisConfig(
        ollama_url=ollama_url,
        ollama_model=selected_model,
        use_ollama=use_ollama,
        top_k_evidence=top_k,
        max_chunk_chars=max_chunk,
        covered_threshold=covered_th,
        partial_threshold=partial_th,
        additional_threshold=additional_th,
        ollama_timeout_seconds=int(timeout_sec),
    )


def _render_charts(report: AnalysisReport) -> None:
    s = report.summary
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Gap Classification Distribution")
        labels = [status for status in ALL_STATUSES if s.status_counts.get(status, 0) > 0]
        values = [s.status_counts[status] for status in labels]
        chart_colors = [STATUS_COLORS[status] for status in labels]

        if values:
            fig_pie = go.Figure(
                data=[
                    go.Pie(
                        labels=labels,
                        values=values,
                        hole=0.48,
                        marker=dict(colors=chart_colors, line=dict(color="#FFFFFF", width=2)),
                        textinfo="label+value+percent",
                        hovertemplate="%{label}: %{value} item(s) (%{percent})<extra></extra>",
                    )
                ]
            )
            fig_pie.update_layout(
                margin=dict(t=20, b=20, l=10, r=10),
                height=360,
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("No findings available to chart.")

    with col2:
        st.subheader("Documentation Coverage & Severity Breakdown")
        client_findings = [f for f in report.findings if f.direction == "client_vs_company"]
        if client_findings:
            df_chart = pd.DataFrame(
                [
                    {
                        "Classification": f.classification,
                        "Severity": f.severity,
                        "Similarity": f.max_similarity,
                    }
                    for f in client_findings
                ]
            )
            grouped = (
                df_chart.groupby(["Classification", "Severity"], as_index=False)
                .size()
                .rename(columns={"size": "Count"})
            )
            fig_bar = px.bar(
                grouped,
                x="Classification",
                y="Count",
                color="Severity",
                barmode="stack",
                category_orders={
                    "Classification": [STATUS_COVERED, STATUS_PARTIAL, STATUS_MISSING, STATUS_CONFLICTING],
                    "Severity": ALL_SEVERITIES,
                },
                color_discrete_map=SEVERITY_COLORS,
                text="Count",
            )
            fig_bar.update_layout(
                margin=dict(t=20, b=20, l=10, r=10),
                height=360,
                xaxis_title="Requirement Status",
                yaxis_title="Number of Requirements",
                legend_title="Severity",
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info("No client requirement findings to display.")


def _style_classification_cell(val: str) -> str:
    fg = STATUS_COLORS.get(val, "#334155")
    bg = STATUS_BG_COLORS.get(val, "#F1F5F9")
    return f"background-color: {bg}; color: {fg}; font-weight: 700;"


def _render_findings_section(report: AnalysisReport) -> None:
    st.subheader("Requirement Comparison Table & Evidence Explorer")

    findings = report.findings
    all_docs = sorted({f.source_doc for f in findings})

    f_col1, f_col2, f_col3, f_col4 = st.columns([2, 2, 2, 2])
    with f_col1:
        selected_statuses = st.multiselect(
            "Filter by Classification",
            options=ALL_STATUSES,
            default=ALL_STATUSES,
        )
    with f_col2:
        selected_severities = st.multiselect(
            "Filter by Severity",
            options=ALL_SEVERITIES,
            default=ALL_SEVERITIES,
        )
    with f_col3:
        selected_docs = st.multiselect(
            "Filter by Source Document",
            options=all_docs,
            default=all_docs,
        )
    with f_col4:
        search_query = st.text_input("Search text / ID", placeholder="e.g. encryption, SLA, GAP-003")

    filtered: List[GapFinding] = []
    q = search_query.strip().lower()
    for f in findings:
        if f.classification not in selected_statuses:
            continue
        if f.severity not in selected_severities:
            continue
        if f.source_doc not in selected_docs:
            continue
        if q:
            haystack = (
                f"{f.finding_id} {f.requirement_ref or ''} {f.requirement_text} "
                f"{f.explanation} {f.recommended_action} {f.source_doc}"
            ).lower()
            if q not in haystack:
                continue
        filtered.append(f)

    st.caption(f"Showing **{len(filtered)}** of **{len(findings)}** total finding(s).")

    if not filtered:
        st.warning("No findings match the current filters.")
        return

    table_rows: List[Dict[str, object]] = []
    for f in filtered:
        preview = f.requirement_text[:130] + ("..." if len(f.requirement_text) > 130 else "")
        top_ev_doc = f.evidence_matches[0].doc_name if f.evidence_matches else "—"
        table_rows.append(
            {
                "ID": f.finding_id,
                "Ref": f.requirement_ref or "—",
                "Source Document": f.source_doc,
                "Section": f.source_section,
                "Requirement / Clause": preview,
                "Classification": f.classification,
                "Severity": f.severity,
                "Max Similarity": round(f.max_similarity, 3),
                "Top Evidence Doc": top_ev_doc,
            }
        )

    df_table = pd.DataFrame(table_rows)
    styled_df = df_table.style.map(_style_classification_cell, subset=["Classification"]).format(
        {"Max Similarity": "{:.3f}"}
    )
    st.dataframe(styled_df, use_container_width=True, hide_index=True)

    st.markdown("### Expandable Supporting Evidence & Corrective Actions")
    for f in filtered:
        fg = STATUS_COLORS.get(f.classification, "#334155")
        bg = STATUS_BG_COLORS.get(f.classification, "#F1F5F9")
        short_title = f.requirement_text[:95] + ("..." if len(f.requirement_text) > 95 else "")
        expander_label = (
            f"{f.finding_id} | {f.classification} ({f.severity}) | "
            f"Sim: {f.max_similarity:.2f} | {f.source_doc} — {short_title}"
        )
        with st.expander(expander_label, expanded=(f.classification in {STATUS_CONFLICTING, STATUS_MISSING})):
            badge = _badge_html(f.classification, fg, bg)
            sev_badge = _badge_html(f"Severity: {f.severity}", SEVERITY_COLORS.get(f.severity, "#334155"), "#F1F5F9")
            st.markdown(f"{badge} &nbsp; {sev_badge} &nbsp; **Max Cosine Similarity:** `{f.max_similarity:.3f}`", unsafe_allow_html=True)

            role_label = "Company Clause (Additional)" if f.direction == "company_additional" else "Client Requirement"
            st.markdown(f"**{role_label}** — *{f.source_doc}* ({f.source_location}, Section: *{f.source_section}*)")
            st.info(f.requirement_text)

            if f.deterministic_cues:
                st.markdown("**Automated Discrepancy Signals:**")
                for cue in f.deterministic_cues:
                    st.markdown(f"- {cue}")

            st.markdown("**Evidence-Based Gap Analysis:**")
            st.write(f.explanation)

            st.markdown("**Recommended Corrective Action:**")
            st.success(f.recommended_action)

            st.markdown("**Retrieved Supporting Evidence (FAISS Top Matches):**")
            if f.evidence_matches:
                for idx, m in enumerate(f.evidence_matches):
                    st.markdown(
                        f"<div class='evidence-card'>"
                        f"<strong>Match #{idx + 1}</strong> &bull; Source: <code>{m.doc_name}</code> "
                        f"({m.location_label} | Section: <em>{m.section_title}</em>) &bull; "
                        f"Cosine Similarity: <strong>{m.similarity:.3f}</strong><br/><br/>"
                        f"{m.text}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No matching excerpts retrieved from the opposite document set.")


def _render_results(report: AnalysisReport) -> None:
    s = report.summary
    st.divider()
    st.header("📊 Semantic Gap Analysis Results")
    st.caption(f"Mode: **{s.analysis_mode}** | Generated: {report.generated_at}")

    # KPI metrics row
    m1, m2, m3, m4, m5, m6, m7 = st.columns(7)
    m1.metric("Weighted Coverage", f"{s.weighted_coverage_pct:.1f}%")
    m2.metric("Strict Coverage", f"{s.strict_coverage_pct:.1f}%")
    m3.metric("Client Reqs", s.total_client_requirements)
    m4.metric("Covered", s.covered_count)
    m5.metric("Partial", s.partially_covered_count)
    m6.metric("Missing", s.missing_count)
    m7.metric("Conflicting / Add'l", f"{s.conflicting_count} / {s.additional_count}")

    st.subheader("Executive Summary")
    st.markdown(f"<div class='summary-card'>{s.executive_summary}</div>", unsafe_allow_html=True)

    st.markdown("")
    _render_charts(report)
    _render_findings_section(report)

    st.divider()
    st.subheader("📄 Export Detailed PDF Report")
    if st.session_state.pdf_bytes is None:
        st.session_state.pdf_bytes = generate_pdf_report(report)

    st.download_button(
        label="⬇️ Download Full PDF Audit Report",
        data=st.session_state.pdf_bytes,
        file_name="semantic_gap_analysis_report.pdf",
        mime="application/pdf",
        type="primary",
    )


def main() -> None:
    _init_session_state()

    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">🔍 Semantic Gap Analyzer</div>
            <div class="hero-sub">
                Evidence-based comparison of Company Documentation vs. Client Documentation using
                <b>PyMuPDF</b>, <b>python-docx</b>, <b>all-MiniLM-L6-v2</b>, <b>FAISS</b>, and local <b>Ollama</b>.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    config = _render_sidebar()

    # Document Upload / Sample Loader Section
    col_company, col_client = st.columns(2)
    with col_company:
        st.subheader("🏢 Company Documentation")
        company_uploads = st.file_uploader(
            "Upload Company Specs, Policies, or Proposals (PDF, DOCX, TXT)",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            key="company_uploader",
        )
    with col_client:
        st.subheader("📋 Client Documentation")
        client_uploads = st.file_uploader(
            "Upload Client RFPs, Requirements, or Compliance Docs (PDF, DOCX, TXT)",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            key="client_uploader",
        )

    btn_col1, btn_col2, btn_col3 = st.columns([1.4, 1.6, 1.0])
    with btn_col1:
        if st.button("📂 Load Sample Documents", use_container_width=True):
            try:
                co_docs, cl_docs = _load_sample_documents()
                st.session_state.sample_company_docs = co_docs
                st.session_state.sample_client_docs = cl_docs
                st.session_state.use_samples = True
                st.session_state.analysis_report = None
                st.session_state.pdf_bytes = None
            except DocumentLoadError as exc:
                st.error(str(exc))

    with btn_col2:
        run_clicked = st.button("🚀 Run Semantic Gap Analysis", type="primary", use_container_width=True)

    with btn_col3:
        if st.button("🧹 Clear", use_container_width=True):
            st.session_state.use_samples = False
            st.session_state.sample_company_docs = []
            st.session_state.sample_client_docs = []
            st.session_state.analysis_report = None
            st.session_state.pdf_bytes = None
            st.rerun()

    # If user uploads custom files, prefer uploaded files over sample files
    if company_uploads or client_uploads:
        st.session_state.use_samples = False

    company_docs: List[ExtractedDocument] = []
    client_docs: List[ExtractedDocument] = []
    load_errors: List[str] = []

    if st.session_state.use_samples:
        company_docs = st.session_state.sample_company_docs
        client_docs = st.session_state.sample_client_docs
        st.info(
            "Loaded built-in sample documents from `sample_docs/` for immediate testing. "
            "Upload your own files above at any time to replace them."
        )
    else:
        for f in company_uploads or []:
            try:
                company_docs.append(load_document(f, doc_side="company"))
            except DocumentLoadError as exc:
                load_errors.append(f"Company doc error: {exc}")
        for f in client_uploads or []:
            try:
                client_docs.append(load_document(f, doc_side="client"))
            except DocumentLoadError as exc:
                load_errors.append(f"Client doc error: {exc}")

    for err in load_errors:
        st.error(err)

    # Show validated document inventory
    if company_docs or client_docs:
        inv1, inv2 = st.columns(2)
        with inv1:
            if company_docs:
                st.caption("**Ready Company Documents:**")
                for d in company_docs:
                    st.caption(f"• `{d.doc_name}` ({d.file_type}, {d.total_chars:,} chars, {d.unit_count} unit(s))")
        with inv2:
            if client_docs:
                st.caption("**Ready Client Documents:**")
                for d in client_docs:
                    st.caption(f"• `{d.doc_name}` ({d.file_type}, {d.total_chars:,} chars, {d.unit_count} unit(s))")

    if run_clicked:
        if not company_docs or not client_docs:
            st.warning(
                "Please upload at least one valid Company document and one valid Client document "
                "(or click **Load Sample Documents**)."
            )
        else:
            if config.use_ollama:
                ok, models, msg = check_ollama_health(config.ollama_url)
                if not ok or not models:
                    st.error(
                        f"Ollama is required for AI Evidence-Based mode but is unavailable: {msg} "
                        "Start Ollama and pull a model (e.g., `ollama pull llama3.2`), or switch "
                        "to 'Semantic-Only Heuristic' mode in the sidebar."
                    )
                    st.stop()

            progress_bar = st.progress(0.0, text="Starting analysis...")
            status_text = st.empty()

            def _on_progress(pct: float, msg: str) -> None:
                progress_bar.progress(pct, text=msg)
                status_text.caption(msg)

            try:
                matcher = get_semantic_matcher()
                report = run_gap_analysis(
                    company_docs=company_docs,
                    client_docs=client_docs,
                    config=config,
                    matcher=matcher,
                    progress_callback=_on_progress,
                )
                st.session_state.analysis_report = report
                st.session_state.pdf_bytes = None
                status_text.empty()
                progress_bar.empty()
            except (OllamaError, ValueError, DocumentLoadError) as exc:
                progress_bar.empty()
                st.error(f"Analysis failed: {exc}")

    if st.session_state.analysis_report is not None:
        _render_results(st.session_state.analysis_report)


if __name__ == "__main__":
    main()
