# Semantic Gap Analyzer

An AI-powered, 100% local **Semantic Gap Analyzer** built with Python and Streamlit. It compares **Company Documentation** against **Client Documentation** (`PDF`, `DOCX`, `TXT`) to detect semantic gaps, missing requirements, partially covered requirements, additional company capabilities, and conflicting statements—backed by traceable source excerpts, similarity scores, interactive charts, local **Ollama** reasoning, and downloadable PDF audit reports.

---

## Key Features

- **Multi-Format Document Ingestion**: Extracts text and provenance metadata (document name, page numbers, sections, tables) from `.pdf` (via **PyMuPDF**), `.docx` (via **python-docx**), and `.txt` files.
- **Requirement & Clause-Aware Chunking**: Normalizes text, detects headings and requirement IDs (e.g., `REQ-01`, `1.2`, bullets), and chunks long sections at sentence boundaries with overlap.
- **Semantic Embeddings & FAISS Retrieval**: Generates L2-normalized embeddings with `sentence-transformers` (`all-MiniLM-L6-v2`) and uses `faiss-cpu` (`IndexFlatIP`) for fast bidirectional cosine similarity matching.
- **Evidence-Based Gap Comparison Engine**:
  - Combines top-$k$ FAISS evidence retrieval with deterministic discrepancy detection (numeric/SLA mismatches, missing compliance standards, negation/limitation cues).
  - Integrates a locally running **Ollama** LLM (`llama3.2`, `llama3.1`, `mistral`, `qwen2.5`, etc.) to classify each requirement into **Covered**, **Partially Covered**, **Missing**, **Conflicting**, or **Additional**, explain gaps using verbatim evidence, and recommend corrective actions.
  - Also supports an explicitly labeled **Semantic-Only Heuristic Mode** when Ollama is disabled.
- **Interactive Streamlit Dashboard**:
  - Executive summary, coverage percentages (Strict & Weighted), and KPI metrics.
  - Interactive Plotly charts for gap distribution and severity breakdown.
  - Filterable requirement comparison table with color-coded classifications and similarity scores.
  - Expandable evidence cards showing retrieved excerpts, source document names, locations, and recommendations.
- **Detailed PDF Audit Report**: One-click export via ReportLab containing executive summary, coverage metrics, gap distribution, severity, evidence excerpts, and corrective actions.

---

## Project Structure

```text
semantic-gap-analyzer/
├── app.py                     # Streamlit dashboard & interactive UI
├── config.py                  # Central configuration, thresholds, and colors
├── requirements.txt           # Python dependencies
├── README.md                  # Setup and usage instructions
├── src/
│   ├── __init__.py
│   ├── models.py              # Typed dataclasses for chunks, matches, and reports
│   ├── document_loader.py     # PDF (PyMuPDF), DOCX (python-docx), TXT extraction
│   ├── chunker.py             # Preprocessing & requirement-aware chunking
│   ├── embedder.py            # all-MiniLM-L6-v2 + FAISS IndexFlatIP matching
│   ├── ollama_client.py       # Local Ollama /api/chat client & JSON parsing
│   ├── gap_analyzer.py        # Evidence-based comparison engine & scoring
│   └── pdf_report.py          # ReportLab multi-page PDF report generator
├── sample_docs/
│   ├── client_rfp_requirements.txt
│   └── company_platform_and_security_spec.txt
└── tests/
    └── test_pipeline.py       # Automated unit & integration tests
```

---

## Windows Installation & Setup

### Prerequisites
- **Windows 10 / 11**
- **Python 3.10 – 3.13** (via standard Python installer, VS Code, or Anaconda)
- **Ollama for Windows** (free, local LLM runtime — no API keys or cloud services required)

### 1. Install Ollama & Download a Local Model
1. Download and install Ollama for Windows from: https://ollama.com/download/windows
2. Open PowerShell or Command Prompt and pull a lightweight, capable model:
   ```powershell
   ollama pull llama3.2
   ```
   *(Optional alternatives: `ollama pull qwen2.5:7b` or `ollama pull mistral`)*
3. Verify Ollama is running and the model is available:
   ```powershell
   ollama list
   ```
   If Ollama is not running in the system tray, start it with:
   ```powershell
   ollama serve
   ```

### 2. Set Up the Python Environment

#### Option A: VS Code / Standard Python (`venv`)
```powershell
cd path\to\semantic-gap-analyzer
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

#### Option B: Anaconda Prompt
```powershell
cd path\to\semantic-gap-analyzer
conda create -n gap-analyzer python=3.11 -y
conda activate gap-analyzer
pip install -r requirements.txt
```

*(Note: On first launch, `sentence-transformers` will download the free `all-MiniLM-L6-v2` model weights (~90 MB) locally and cache them for offline reuse.)*

---

## Running the Application

Start the Streamlit app from the project root:

```powershell
streamlit run app.py
```

Your browser will open automatically at `http://localhost:8501`.

### Quick Test with Sample Documents
1. In the app, click **Load Sample Documents** to load the bundled `sample_docs/` pair (`client_rfp_requirements.txt` and `company_platform_and_security_spec.txt`).
2. Verify **Ollama** shows connected in the left sidebar (or select **Semantic-Only Heuristic** mode to test vector matching + discrepancy rules without an LLM).
3. Click **Run Semantic Gap Analysis**.
4. Inspect the KPI metrics, interactive Plotly charts, comparison table, expandable evidence excerpts, and click **Download Full PDF Audit Report**.

---

## Running Automated Tests

```powershell
pytest -v
```
