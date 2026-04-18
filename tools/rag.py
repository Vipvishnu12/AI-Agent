from __future__ import annotations

import os
import pickle
import warnings
import logging
from dataclasses import dataclass
from typing import Any, Dict, List

import faiss
import numpy as np

os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
warnings.filterwarnings("ignore", message=r"Accessing `__path__` from .*", category=FutureWarning)
warnings.filterwarnings("ignore", message=r"Notes:\s*- UNEXPECTED:.*", category=UserWarning)

from sentence_transformers import SentenceTransformer

logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)

from tools.gemini_client import GeminiClient
from utils.helpers import chunk_text


@dataclass
class RAGChunk:
    text: str
    source: str


class RAGStore:
    def __init__(self, index_path: str = "data/faiss.index", meta_path: str = "data/faiss_meta.pkl") -> None:
        self.index_path = index_path
        self.meta_path = meta_path
        self.dimension = 384
        self.index = faiss.IndexFlatL2(self.dimension)
        self.metadata: List[RAGChunk] = []
        self._fallback_model = SentenceTransformer("all-MiniLM-L6-v2")

        api_key = "AIzaSyBkhplrmTbp6vEu-hfNzWwPkhFlMTSXOis"
        self._gemini_client = GeminiClient(api_key=api_key) if api_key else None

        self._ensure_data_dir()
        self._load()

    def _ensure_data_dir(self) -> None:
        directory = os.path.dirname(self.index_path)
        if directory:
            os.makedirs(directory, exist_ok=True)

    def _embed(self, text: str) -> np.ndarray:
        if self._gemini_client is not None:
            try:
                vector = self._gemini_client.embed_text(text)
                return np.array(vector, dtype=np.float32)
            except Exception:  # noqa: BLE001
                pass

        vector = self._fallback_model.encode(text)
        return np.array(vector, dtype=np.float32)

    def _normalize_dimension(self, vector: np.ndarray) -> np.ndarray:
        if vector.shape[0] == self.dimension:
            return vector
        if vector.shape[0] > self.dimension:
            return vector[: self.dimension]

        padded = np.zeros((self.dimension,), dtype=np.float32)
        padded[: vector.shape[0]] = vector
        return padded

    def add_documents(self, docs: List[Dict[str, str]], chunk_size: int = 900, overlap: int = 120) -> int:
        additions = 0
        vectors: List[np.ndarray] = []

        for doc in docs:
            source = doc.get("source", "unknown")
            text = doc.get("text", "")
            for chunk in chunk_text(text, chunk_size=chunk_size, overlap=overlap):
                vec = self._normalize_dimension(self._embed(chunk))
                vectors.append(vec)
                self.metadata.append(RAGChunk(text=chunk, source=source))
                additions += 1

        if vectors:
            matrix = np.vstack(vectors).astype(np.float32)
            self.index.add(matrix)
            self._persist()

        return additions

    def retrieve(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        if not query.strip() or self.index.ntotal == 0:
            return []

        vec = self._normalize_dimension(self._embed(query))
        query_matrix = np.expand_dims(vec.astype(np.float32), axis=0)
        distances, indices = self.index.search(query_matrix, min(top_k, self.index.ntotal))

        hits: List[Dict[str, Any]] = []
        for distance, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            chunk = self.metadata[idx]
            hits.append(
                {
                    "text": chunk.text,
                    "source": chunk.source,
                    "distance": float(distance),
                }
            )

        return hits

    def _persist(self) -> None:
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "wb") as fh:
            pickle.dump(self.metadata, fh)

    def _load(self) -> None:
        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)
        if os.path.exists(self.meta_path):
            with open(self.meta_path, "rb") as fh:
                self.metadata = pickle.load(fh)
