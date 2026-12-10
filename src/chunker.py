"""Intelligent preprocessing and requirement/clause-aware document chunking."""

import re
from typing import List, Optional, Tuple

from config import (
    DEFAULT_CHUNK_OVERLAP_CHARS,
    DEFAULT_MAX_CHUNK_CHARS,
    DEFAULT_MIN_CHUNK_CHARS,
)
from src.models import DocumentChunk, ExtractedDocument

# Patterns for structural headings, numbered requirements, and bullet points
HEADING_RE = re.compile(
    r"^(?:#{1,4}\s+.+|"
    r"\d+(?:\.\d+)*[.)]?\s+[A-Z][A-Za-z0-9 ,&/\-()]{2,85}:?$|"
    r"[A-Z][A-Z0-9 ,&/\-()]{3,75}:?)$"
)
REQ_ID_RE = re.compile(
    r"^(?:[A-Z]{2,8}[-_]\d+(?:\.\d+)*|"
    r"\d+(?:\.\d+)+(?=[.)\s]))",
)
ITEM_START_RE = re.compile(
    r"^(?:[-*•]\s+|\d+(?:\.\d+)*[.)]\s+|"
    r"[A-Z]{2,8}[-_]\d+(?:\.\d+)*[:.\s-]+)",
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])")


def preprocess_text(text: str) -> str:
    """Normalize line endings, whitespace, and bullet glyphs while keeping structure."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse excessive spaces/tabs per line, preserve line breaks for structure detection
    cleaned_lines = []
    for line in text.split("\n"):
        normalized = re.sub(r"[ \t]+", " ", line).strip()
        cleaned_lines.append(normalized)
    # Collapse 3+ consecutive blank lines down to 2
    joined = "\n".join(cleaned_lines)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def _is_heading(line: str) -> bool:
    """Detect whether a single line represents a section heading rather than a full requirement."""
    stripped = line.strip()
    if not stripped or len(stripped) > 95:
        return False
    if stripped.startswith("#"):
        return True
    # Avoid treating full requirement sentences ending in a period as headings
    if stripped.endswith(".") and not re.match(r"^\d+(?:\.\d+)*\s+[A-Z]", stripped):
        return False
    if REQ_ID_RE.match(stripped) and len(stripped.split()) > 6:
        return False
    if len(stripped.split()) <= 12 and HEADING_RE.match(stripped):
        return True
    # Title-case standalone header line (no ending period, no requirement ID, short)
    if (
        not stripped.endswith(".")
        and not REQ_ID_RE.match(stripped)
        and not ITEM_START_RE.match(stripped)
        and len(stripped.split()) <= 12
        and sum(1 for w in stripped.split() if w and w[0].isupper()) >= max(2, len(stripped.split()) // 2)
    ):
        return True
    return False


def _clean_heading(line: str) -> str:
    return re.sub(r"^#{1,4}\s*", "", line).rstrip(":").strip()


def _extract_requirement_ref(text: str) -> Optional[str]:
    match = REQ_ID_RE.match(text.strip())
    if match:
        return match.group(0).rstrip(".:- ").upper()
    return None


def _split_long_block(
    text: str,
    max_chars: int,
    overlap_chars: int,
) -> List[str]:
    """Split an oversized block at sentence boundaries with optional overlap."""
    if len(text) <= max_chars:
        return [text]

    sentences = SENTENCE_SPLIT_RE.split(text)
    if len(sentences) == 1:
        # Fallback word-boundary split for long unpunctuated blocks
        words = text.split()
        chunks: List[str] = []
        current: List[str] = []
        current_len = 0
        for word in words:
            if current_len + len(word) + 1 > max_chars and current:
                chunks.append(" ".join(current))
                overlap_words = current[-max(1, overlap_chars // 6) :] if overlap_chars > 0 else []
                current = list(overlap_words)
                current_len = sum(len(w) + 1 for w in current)
            current.append(word)
            current_len += len(word) + 1
        if current:
            chunks.append(" ".join(current))
        return chunks

    chunks = []
    buf = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(buf) + len(sent) + 1 <= max_chars:
            buf = f"{buf} {sent}".strip()
        else:
            if buf:
                chunks.append(buf)
                tail = buf[-overlap_chars:].strip() if overlap_chars > 0 and len(buf) > overlap_chars else ""
                buf = f"{tail} {sent}".strip() if tail else sent
            else:
                chunks.extend(_split_long_block(sent, max_chars, overlap_chars))
                buf = ""
    if buf:
        chunks.append(buf)
    return chunks


def _segment_section_text(text: str) -> List[Tuple[str, str]]:
    """Group lines into (section_title, logical_block) tuples."""
    lines = text.split("\n")
    current_section = "General"
    blocks: List[Tuple[str, str]] = []
    buffer: List[str] = []

    def flush_buffer() -> None:
        if buffer:
            joined = " ".join(buffer).strip()
            if joined:
                blocks.append((current_section, joined))
            buffer.clear()

    for line in lines:
        stripped = line.strip()
        if not stripped:
            flush_buffer()
            continue

        # Filter obvious standalone page numbers like "Page 3" or "3"
        if re.fullmatch(r"(?:page\s*\d+(?:\s*of\s*\d+)?|\d{1,3})", stripped, re.IGNORECASE):
            continue

        if _is_heading(stripped):
            flush_buffer()
            current_section = _clean_heading(stripped)
            continue

        if ITEM_START_RE.match(stripped):
            flush_buffer()
            buffer.append(stripped)
            continue

        buffer.append(stripped)

    flush_buffer()
    return blocks


def chunk_documents(
    documents: List[ExtractedDocument],
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    min_chunk_chars: int = DEFAULT_MIN_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_CHUNK_OVERLAP_CHARS,
) -> List[DocumentChunk]:
    """Convert extracted documents into traceable, semantically coherent DocumentChunks."""
    all_chunks: List[DocumentChunk] = []
    counter = 1

    for doc in documents:
        side_prefix = "CL" if doc.doc_side == "client" else "CO"
        for section in doc.sections:
            cleaned = preprocess_text(section.text)
            logical_blocks = _segment_section_text(cleaned)

            # Merge tiny consecutive blocks within the same section if below min_chunk_chars
            merged_blocks: List[Tuple[str, str]] = []
            for sec_title, block_text in logical_blocks:
                if (
                    merged_blocks
                    and merged_blocks[-1][0] == sec_title
                    and len(merged_blocks[-1][1]) < min_chunk_chars
                    and not ITEM_START_RE.match(block_text)
                ):
                    prev_sec, prev_txt = merged_blocks[-1]
                    merged_blocks[-1] = (prev_sec, f"{prev_txt} {block_text}".strip())
                else:
                    merged_blocks.append((sec_title, block_text))

            for sec_title, block_text in merged_blocks:
                if len(block_text) < min_chunk_chars and len(block_text.split()) < 4:
                    continue

                sub_chunks = _split_long_block(block_text, max_chunk_chars, overlap_chars)
                req_ref = _extract_requirement_ref(block_text)

                for sub_text in sub_chunks:
                    chunk_id = f"{side_prefix}-{counter:03d}"
                    counter += 1
                    # Prefix section context lightly for stronger semantic retrieval if not already present
                    enriched_text = sub_text
                    if sec_title != "General" and sec_title.lower() not in sub_text.lower():
                        enriched_text = f"[{sec_title}] {sub_text}"

                    all_chunks.append(
                        DocumentChunk(
                            chunk_id=chunk_id,
                            doc_name=doc.doc_name,
                            doc_side=doc.doc_side,
                            section_title=sec_title,
                            location_label=section.location_label,
                            text=enriched_text,
                            requirement_ref=req_ref or chunk_id,
                        )
                    )

    return all_chunks
