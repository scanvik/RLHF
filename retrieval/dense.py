import hashlib
import math
import threading
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import torch

from core.hardware import get_device_strategy
from retrieval.schemas import RetrievalDocument, SearchResult


class SimpleHashEmbedder:
    """Deterministic character n-gram hashing baseline.

    Produces dense vectors without a pretrained model; similarity is lexical/subword-based,
    not learned semantic similarity.
    """

    def __init__(self, dim: int = 128, ngram_range: tuple = (2, 4)):
        self.dim = dim
        self.ngram_range = ngram_range

    def encode(self, text: str) -> torch.Tensor:
        clean = text.lower().strip()
        vec = torch.zeros(self.dim, dtype=torch.float32)
        if not clean:
            return vec

        ngrams = []
        for n in range(self.ngram_range[0], self.ngram_range[1] + 1):
            if len(clean) >= n:
                for i in range(len(clean) - n + 1):
                    ngrams.append(clean[i : i + n])
            else:
                ngrams.append(clean)

        for gram in ngrams:
            # Deterministic MD5 hash bucket
            h = int(hashlib.md5(gram.encode("utf-8")).hexdigest()[:8], 16)
            idx = h % self.dim
            sign = 1.0 if (h >> 31) & 1 else -1.0
            vec[idx] += sign

        norm = torch.norm(vec, p=2)
        if norm > 1e-12:
            vec = vec / norm
        return vec

    def __call__(self, text: str) -> torch.Tensor:
        return self.encode(text)


class DenseEmbeddingIndex:
    """Vector index for dense semantic retrieval with cosine similarity."""

    def __init__(
        self,
        dim: int = 128,
        embedder: Optional[Callable[[str], Union[torch.Tensor, np.ndarray, Sequence[float]]]] = None,
        device: Optional[torch.device] = None,
    ):
        self.dim = dim
        self.device = device or get_device_strategy().device
        self.embedder = embedder or SimpleHashEmbedder(dim=dim)

        self._lock = threading.RLock()
        self.documents: Dict[str, RetrievalDocument] = {}
        self.doc_ids: List[str] = []
        self.embedding_matrix: Optional[torch.Tensor] = None

    def _to_unit_tensor(self, vector: Union[torch.Tensor, np.ndarray, Sequence[float]]) -> torch.Tensor:
        """Convert input vector to a normalized finite 1D float32 PyTorch tensor."""
        if isinstance(vector, torch.Tensor):
            t = vector.detach().to(dtype=torch.float32, device="cpu")
        elif isinstance(vector, np.ndarray):
            t = torch.from_numpy(vector.astype(np.float32))
        else:
            t = torch.tensor(vector, dtype=torch.float32)

        if t.ndim > 1:
            t = t.squeeze()
            if t.ndim == 0 and self.dim == 1:
                t = t.reshape(1)
        if t.ndim != 1 or t.shape[0] != self.dim:
            raise ValueError(f"Expected embedding vector of dimension ({self.dim},), got shape {tuple(t.shape)}")
        if not bool(torch.isfinite(t).all()):
            raise ValueError("Embedding vector contains non-finite (NaN or Inf) values.")

        norm = torch.norm(t, p=2)
        if norm > 1e-12:
            t = t / norm
        return t

    def add_document(
        self,
        document: RetrievalDocument,
        embedding: Optional[Union[torch.Tensor, np.ndarray, Sequence[float]]] = None,
    ) -> None:
        """Add a document and its embedding vector to the index."""
        raw_emb = self.embedder(document.text) if embedding is None else embedding
        vec = self._to_unit_tensor(raw_emb).unsqueeze(0)  # (1, dim)

        with self._lock:
            if document.doc_id in self.documents:
                self.remove_document(document.doc_id)

            self.documents[document.doc_id] = document
            self.doc_ids.append(document.doc_id)

            if self.embedding_matrix is None:
                self.embedding_matrix = vec
            else:
                self.embedding_matrix = torch.cat([self.embedding_matrix, vec], dim=0)

    def add_documents(
        self,
        documents: List[RetrievalDocument],
        embeddings: Optional[Sequence[Union[torch.Tensor, np.ndarray, Sequence[float]]]] = None,
    ) -> None:
        """Batch add documents to the dense index with a single matrix concatenation."""
        if not documents:
            return
        if embeddings is not None and len(embeddings) != len(documents):
            raise ValueError(
                f"Embeddings length ({len(embeddings)}) must match documents length ({len(documents)})."
            )

        prepared: List[tuple[RetrievalDocument, torch.Tensor]] = []
        for i, doc in enumerate(documents):
            raw_emb = self.embedder(doc.text) if embeddings is None else embeddings[i]
            prepared.append((doc, self._to_unit_tensor(raw_emb)))

        with self._lock:
            deduped: Dict[str, tuple[RetrievalDocument, torch.Tensor]] = {}
            for doc, vec in prepared:
                deduped[doc.doc_id] = (doc, vec)

            if self.doc_ids and any(doc_id in self.documents for doc_id in deduped):
                keep_indices = [idx for idx, existing_id in enumerate(self.doc_ids) if existing_id not in deduped]
                for doc_id in deduped:
                    self.documents.pop(doc_id, None)
                self.doc_ids = [self.doc_ids[idx] for idx in keep_indices]
                if self.embedding_matrix is not None:
                    self.embedding_matrix = self.embedding_matrix[keep_indices] if keep_indices else None

            new_vecs = []
            for doc_id, (doc, vec) in deduped.items():
                self.documents[doc_id] = doc
                self.doc_ids.append(doc_id)
                new_vecs.append(vec)

            batch_matrix = torch.stack(new_vecs, dim=0)
            if self.embedding_matrix is None:
                self.embedding_matrix = batch_matrix
            else:
                self.embedding_matrix = torch.cat([self.embedding_matrix, batch_matrix], dim=0)

    def remove_document(self, doc_id: str) -> None:
        """Remove a document from the index by ID."""
        with self._lock:
            if doc_id not in self.documents:
                return

            idx = self.doc_ids.index(doc_id)
            self.doc_ids.pop(idx)
            del self.documents[doc_id]

            if self.embedding_matrix is not None:
                if len(self.doc_ids) == 0:
                    self.embedding_matrix = None
                else:
                    self.embedding_matrix = torch.cat(
                        [self.embedding_matrix[:idx], self.embedding_matrix[idx + 1 :]], dim=0
                    )

    def search(
        self,
        query: Union[str, torch.Tensor, np.ndarray, Sequence[float]],
        top_k: int = 10,
    ) -> List[SearchResult]:
        """Perform dense cosine similarity search."""
        if top_k <= 0:
            return []

        if isinstance(query, str):
            q_vec = self._to_unit_tensor(self.embedder(query))
        else:
            q_vec = self._to_unit_tensor(query)

        with self._lock:
            if len(self.doc_ids) == 0 or self.embedding_matrix is None:
                return []

            # Cosine similarity via dot product (both matrix and query are L2 normalized)
            scores = torch.matmul(self.embedding_matrix, q_vec)  # (N,)

            k = min(top_k, len(self.doc_ids))
            top_scores, top_indices = torch.topk(scores, k=k, largest=True)

            results = []
            for rank, (score_val, idx_val) in enumerate(zip(top_scores.tolist(), top_indices.tolist(), strict=True), start=1):
                doc_id = self.doc_ids[idx_val]
                doc = self.documents[doc_id]
                results.append(
                    SearchResult(
                        doc_id=doc.doc_id,
                        score=float(score_val),
                        text=doc.text,
                        metadata=dict(doc.metadata),
                        url=doc.url,
                        rank=rank,
                        sub_scores={"dense": float(score_val)},
                    )
                )

            return results

    def clear(self) -> None:
        """Clear the entire index."""
        with self._lock:
            self.documents.clear()
            self.doc_ids.clear()
            self.embedding_matrix = None

    def __len__(self) -> int:
        with self._lock:
            return len(self.doc_ids)
