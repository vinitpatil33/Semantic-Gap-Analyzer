"""Semantic embedding generation (all-MiniLM-L6-v2) and FAISS cosine similarity indexing."""

from typing import List, Optional, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL_NAME
from src.models import DocumentChunk, EvidenceMatch


class SemanticMatcher:
    """Wraps SentenceTransformer embeddings and FAISS IndexFlatIP for cosine search."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        model_instance: Optional[SentenceTransformer] = None,
    ) -> None:
        self.model_name = model_name
        if model_instance is not None:
            self.model = model_instance
        else:
            try:
                # Prefer cached local weights on CPU so GPU VRAM stays free for local Ollama LLMs
                self.model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
            except Exception:
                self.model = SentenceTransformer(model_name, device="cpu")

    def encode_chunks(self, chunks: List[DocumentChunk]) -> np.ndarray:
        """Encode chunks into L2-normalized float32 vectors for exact cosine similarity."""
        if not chunks:
            dim = self.model.get_sentence_embedding_dimension()
            return np.zeros((0, dim), dtype="float32")

        texts = [c.text for c in chunks]
        embeddings = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        vectors = np.asarray(embeddings, dtype="float32")
        # Ensure unit length even if upstream version skips normalization
        faiss.normalize_L2(vectors)
        return vectors

    @staticmethod
    def build_index(vectors: np.ndarray) -> faiss.IndexFlatIP:
        """Create a FAISS inner-product index over L2-normalized vectors (= cosine similarity)."""
        if vectors.ndim != 2 or vectors.shape[0] == 0:
            raise ValueError("Cannot build FAISS index from empty embedding matrix.")
        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)
        return index

    def retrieve_matches(
        self,
        query_chunks: List[DocumentChunk],
        corpus_chunks: List[DocumentChunk],
        top_k: int = 3,
        query_vectors: Optional[np.ndarray] = None,
        corpus_vectors: Optional[np.ndarray] = None,
    ) -> List[Tuple[DocumentChunk, List[EvidenceMatch]]]:
        """Find top-k semantically similar corpus chunks for each query chunk."""
        if not query_chunks:
            return []
        if not corpus_chunks:
            return [(qc, []) for qc in query_chunks]

        q_vecs = query_vectors if query_vectors is not None else self.encode_chunks(query_chunks)
        c_vecs = corpus_vectors if corpus_vectors is not None else self.encode_chunks(corpus_chunks)

        index = self.build_index(c_vecs)
        k = min(top_k, len(corpus_chunks))
        scores, indices = index.search(q_vecs, k)

        results: List[Tuple[DocumentChunk, List[EvidenceMatch]]] = []
        for row_idx, q_chunk in enumerate(query_chunks):
            matches: List[EvidenceMatch] = []
            for score, corpus_idx in zip(scores[row_idx], indices[row_idx]):
                if corpus_idx < 0:
                    continue
                target = corpus_chunks[int(corpus_idx)]
                # Clamp cosine similarity cleanly into [0.0, 1.0] for display consistency
                sim = float(max(0.0, min(1.0, score)))
                matches.append(
                    EvidenceMatch(
                        chunk_id=target.chunk_id,
                        doc_name=target.doc_name,
                        section_title=target.section_title,
                        location_label=target.location_label,
                        text=target.text,
                        similarity=round(sim, 4),
                    )
                )
            results.append((q_chunk, matches))
        return results
