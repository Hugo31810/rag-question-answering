"""Recuperación léxica con BM25 (índice invertido con pesado BM25)."""

import re

import numpy as np
from rank_bm25 import BM25Okapi

from rag_question_answering.retrieval.base import Retriever


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenisation."""
    return re.findall(r'\w+', text.lower())


class BM25Retriever(Retriever):
    """BM25 (Okapi) over title + paragraph text. Fast; good with exact terms, weak with synonyms."""

    name = 'bm25'

    def index(self) -> None:
        corpus = [tokenize(self.document_text(row)) for row in self.contexts.itertuples()]
        self.bm25 = BM25Okapi(corpus)

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        top_k = np.argsort(scores)[::-1][:k]
        return [(self.ids[i], float(scores[i])) for i in top_k]
