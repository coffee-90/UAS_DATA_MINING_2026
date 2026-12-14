from collections import Counter
import json
import math
from pathlib import Path
from typing import Any

import faiss
import numpy as np


class FAISSIndexWrapper:
    """Thin persistent wrapper over faiss.IndexFlatIP for L2-normalized vectors."""

    def __init__(self, dim: int | None = None, index: faiss.Index | None = None) -> None:
        self._index: faiss.Index | None = index
        if self._index is None and dim is not None:
            self._index = faiss.IndexFlatIP(dim)

    @property
    def ntotal(self) -> int:
        return int(self._index.ntotal) if self._index is not None else 0

    def add(self, vectors: np.ndarray) -> None:
        arr = np.ascontiguousarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[0] == 0:
            return
        if self._index is None:
            self._index = faiss.IndexFlatIP(arr.shape[1])
        self._index.add(arr)

    def search_all(self, query_vec: np.ndarray) -> np.ndarray:
        """Return dense similarity scores aligned with insertion order."""
        if self._index is None or self._index.ntotal == 0:
            return np.zeros(0, dtype=np.float32)
        q = np.ascontiguousarray(query_vec, dtype=np.float32).reshape(1, -1)
        k = int(self._index.ntotal)
        scores, indices = self._index.search(q, k)
        aligned = np.full(k, -1.0, dtype=np.float32)
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                aligned[int(idx)] = float(score)
        return aligned

    def reconstruct_all(self) -> np.ndarray:
        if self._index is None or self._index.ntotal == 0:
            return np.zeros((0, 0), dtype=np.float32)
        return np.asarray(self._index.reconstruct_n(0, int(self._index.ntotal)), dtype=np.float32)

    def save(self, dir_path: Path, metadata: dict[str, Any], manifest: list[dict[str, Any]]) -> None:
        if self._index is None:
            return
        dir_path.mkdir(parents=True, exist_ok=True)
        raw = faiss.serialize_index(self._index)
        (dir_path / "vectors.faiss").write_bytes(raw.tobytes())
        (dir_path / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
        (dir_path / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, dir_path: Path) -> tuple["FAISSIndexWrapper", dict[str, Any], list[dict[str, Any]]] | None:
        vec_file = dir_path / "vectors.faiss"
        meta_file = dir_path / "metadata.json"
        man_file = dir_path / "manifest.json"
        if not (vec_file.exists() and meta_file.exists() and man_file.exists()):
            return None
        try:
            arr = np.frombuffer(vec_file.read_bytes(), dtype=np.uint8)
            index = faiss.deserialize_index(arr)
            metadata = json.loads(meta_file.read_text(encoding="utf-8"))
            manifest = json.loads(man_file.read_text(encoding="utf-8"))
            return cls(index=index), metadata, manifest
        except Exception:
            return None


class BM25Scorer:
    """Okapi BM25 lexical scorer over preprocessed token lists."""

    def __init__(self, tokenized_docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(tokenized_docs)
        self.doc_freqs: list[Counter[str]] = [Counter(doc) for doc in tokenized_docs]
        self.doc_lens = np.array([len(doc) for doc in tokenized_docs], dtype=np.float32)
        self.avgdl = float(self.doc_lens.mean()) if self.n_docs > 0 else 1.0

        df: Counter[str] = Counter()
        for freq in self.doc_freqs:
            for term in freq:
                df[term] += 1
        self.idf: dict[str, float] = {
            term: math.log((self.n_docs - count + 0.5) / (count + 0.5) + 1.0)
            for term, count in df.items()
        }

    def score(self, query_tokens: list[str]) -> np.ndarray:
        if self.n_docs == 0 or not query_tokens:
            return np.zeros(self.n_docs, dtype=np.float32)

        scores = np.zeros(self.n_docs, dtype=np.float32)
        avgdl = self.avgdl if self.avgdl > 0 else 1.0
        for i, freq in enumerate(self.doc_freqs):
            dl = float(self.doc_lens[i])
            total = 0.0
            for term in query_tokens:
                tf = freq.get(term, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                total += idf * ((tf * (self.k1 + 1.0)) / denom)
            scores[i] = total
        return scores
