"""Central configuration and visual styling constants for Semantic Gap Analyzer."""

from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DOCS_DIR = BASE_DIR / "sample_docs"

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2"

# Chunking defaults
DEFAULT_MAX_CHUNK_CHARS = 700
DEFAULT_MIN_CHUNK_CHARS = 45
DEFAULT_CHUNK_OVERLAP_CHARS = 100

# Retrieval & matching defaults
DEFAULT_TOP_K_EVIDENCE = 3
DEFAULT_SIMILARITY_COVERED_THRESHOLD = 0.72
DEFAULT_SIMILARITY_PARTIAL_THRESHOLD = 0.45
DEFAULT_ADDITIONAL_NOVELTY_THRESHOLD = 0.48

# Classification labels
STATUS_COVERED = "Covered"
STATUS_PARTIAL = "Partially Covered"
STATUS_MISSING = "Missing"
STATUS_CONFLICTING = "Conflicting"
STATUS_ADDITIONAL = "Additional"

ALL_STATUSES = [
    STATUS_COVERED,
    STATUS_PARTIAL,
    STATUS_MISSING,
    STATUS_CONFLICTING,
    STATUS_ADDITIONAL,
]

SEVERITY_CRITICAL = "Critical"
SEVERITY_HIGH = "High"
SEVERITY_MEDIUM = "Medium"
SEVERITY_LOW = "Low"
SEVERITY_INFO = "Info"

ALL_SEVERITIES = [
    SEVERITY_CRITICAL,
    SEVERITY_HIGH,
    SEVERITY_MEDIUM,
    SEVERITY_LOW,
    SEVERITY_INFO,
]

STATUS_COLORS = {
    STATUS_COVERED: "#16A34A",      # Green
    STATUS_PARTIAL: "#D97706",      # Amber
    STATUS_MISSING: "#DC2626",      # Red
    STATUS_CONFLICTING: "#9333EA",  # Purple
    STATUS_ADDITIONAL: "#0284C7",   # Blue
}

STATUS_BG_COLORS = {
    STATUS_COVERED: "#DCFCE7",
    STATUS_PARTIAL: "#FEF3C7",
    STATUS_MISSING: "#FEE2E2",
    STATUS_CONFLICTING: "#F3E8FF",
    STATUS_ADDITIONAL: "#E0F2FE",
}

SEVERITY_COLORS = {
    SEVERITY_CRITICAL: "#991B1B",
    SEVERITY_HIGH: "#DC2626",
    SEVERITY_MEDIUM: "#D97706",
    SEVERITY_LOW: "#2563EB",
    SEVERITY_INFO: "#475569",
}


@dataclass
class AnalysisConfig:
    """Runtime configuration for a Semantic Gap Analyzer execution."""

    ollama_url: str = DEFAULT_OLLAMA_URL
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    use_ollama: bool = True
    top_k_evidence: int = DEFAULT_TOP_K_EVIDENCE
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS
    min_chunk_chars: int = DEFAULT_MIN_CHUNK_CHARS
    chunk_overlap_chars: int = DEFAULT_CHUNK_OVERLAP_CHARS
    covered_threshold: float = DEFAULT_SIMILARITY_COVERED_THRESHOLD
    partial_threshold: float = DEFAULT_SIMILARITY_PARTIAL_THRESHOLD
    additional_threshold: float = DEFAULT_ADDITIONAL_NOVELTY_THRESHOLD
    ollama_timeout_seconds: int = 180
