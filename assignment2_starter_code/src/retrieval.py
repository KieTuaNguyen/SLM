from __future__ import annotations

from typing import Any, Dict, List, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


Chunk = Dict[str, Any]


class EmbeddingRetriever:
    """
    FAISS-based semantic retriever.
    """

    def __init__(self, embedding_model_name: str):

        self.model = SentenceTransformer(
            embedding_model_name
        )

        self.chunks: List[Chunk] = []

        self.index = None

    def _build_embedding_text(
        self,
        chunk: Chunk,
    ) -> str:
        """
        Create metadata-enhanced embedding text.
        """

        return (
            f"Play: {chunk.get('play', '')}\n"
            f"Speaker: {chunk.get('speaker', '')}\n"
            f"Act: {chunk.get('act', '')}\n"
            f"Scene: {chunk.get('scene', '')}\n"
            f"Text: {chunk.get('text', '')}"
        )

    def build_index(
        self,
        chunks: List[Chunk],
    ) -> None:

        if not chunks:
            raise ValueError("No chunks provided.")

        self.chunks = chunks

        texts = [
            self._build_embedding_text(chunk)
            for chunk in chunks
        ]

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True,
        )

        embeddings = embeddings.astype("float32")

        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)

        self.index.add(embeddings)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
    ) -> List[Tuple[Chunk, float]]:

        if self.index is None:
            raise RuntimeError(
                "Index has not been built."
            )

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
        ).astype("float32")

        faiss.normalize_L2(query_embedding)

        scores, indices = self.index.search(
            query_embedding,
            top_k,
        )

        results = []

        for score, idx in zip(
            scores[0],
            indices[0],
        ):

            if idx < 0:
                continue

            results.append(
                (
                    self.chunks[idx],
                    float(score),
                )
            )

        return results