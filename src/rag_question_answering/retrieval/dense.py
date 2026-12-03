"""Recuperación densa con un bi-encoder de sentence-transformers (embeddings cacheados)."""

import numpy as np
from sentence_transformers import SentenceTransformer

from rag_question_answering.config import DEFAULT_EMBEDDING_MODEL, INTERIM_DATA_DIR
from rag_question_answering.evaluation import model_slug
from rag_question_answering.retrieval.base import Retriever


class DenseRetriever(Retriever):
    """
    Bi-encoder: question and chunks are encoded independently and compared with
    cosine similarity (normalised embeddings).

    The chunk embeddings are precomputed once at indexing time and cached in
    data/interim/, so later experiments only need to encode the questions.
    """

    name = 'dense'

    def __init__(self, contexts, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self.name = f'dense-{model_slug(model_name.split("/")[-1])}'
        super().__init__(contexts)

    def index(self) -> None:
        self.encoder = SentenceTransformer(self.model_name)
        cache = INTERIM_DATA_DIR / f'embeddings_{model_slug(self.model_name)}.npy'
        if cache.exists():
            self.embeddings = np.load(cache)
        else:
            texts = [self.document_text(row) for row in self.contexts.itertuples()]
            self.embeddings = self.encoder.encode(
                texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True
            )
            np.save(cache, self.embeddings)
        assert len(self.embeddings) == len(self.ids), 'Stale embedding cache: delete it'

    def search_batch(self, queries: list[str], k: int = 5) -> list[list[tuple[str, float]]]:
        query_emb = self.encoder.encode(queries, normalize_embeddings=True, batch_size=64)
        scores = query_emb @ self.embeddings.T
        top_k = np.argsort(-scores, axis=1)[:, :k]
        return [[(self.ids[j], float(scores[i, j])) for j in row] for i, row in enumerate(top_k)]

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        return self.search_batch([query], k)[0]
