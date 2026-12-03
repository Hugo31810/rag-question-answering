"""Selección de candidatos (Tema 4): interfaz común de los módulos de recuperación.

The internal collection is the corpus. Each paragraph of contexts.json is already a
chunk (fragmentación por párrafos), so no further chunking is applied by default.
The article title is kept as metadata and prepended to the indexed text.
"""

from abc import ABC, abstractmethod

import pandas as pd


class Retriever(ABC):
    """
    Base retriever (módulo de recuperación).

    Subclasses implement ``index`` (indexación del corpus) and ``search``, which
    returns the top-k chunks with their score. The score of the best candidate is
    later compared with a threshold (umbral) to filter irrelevant results and
    abstain when there is no evidence.
    """

    name = 'base'

    def __init__(self, contexts: pd.DataFrame) -> None:
        self.contexts = contexts.reset_index(drop=True)
        self.ids = self.contexts['id'].tolist()
        self.index()

    @staticmethod
    def document_text(row) -> str:
        """Text indexed for each paragraph: article title + paragraph text."""
        return f'{row.title.replace("_", " ")}. {row.text}'

    @abstractmethod
    def index(self) -> None:
        """Build the index over self.contexts."""

    @abstractmethod
    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        """
        Retrieve the k most relevant paragraphs.

        Parameters
        ----------
        query : str
            Question
        k : int
            Number of paragraphs to return

        Returns
        -------
        list of (str, float)
            (paragraph id, score) pairs sorted by decreasing score
        """

    def search_batch(self, queries: list[str], k: int = 5) -> list[list[tuple[str, float]]]:
        """Retrieve for several queries (override if the retriever can batch)."""
        return [self.search(q, k) for q in queries]
