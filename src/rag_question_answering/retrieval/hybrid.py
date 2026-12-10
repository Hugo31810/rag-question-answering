"""Búsqueda híbrida en paralelo: fusión de rankings con Reciprocal Rank Fusion (Tema 4)."""

from collections import defaultdict

from rag_question_answering.retrieval.base import Retriever


class HybridRetriever(Retriever):
    """
    Run several retrievers in parallel and fuse their rankings with RRF.

    Lexical (BM25) and dense (bi-encoder) retrieval fail in different cases: BM25
    finds exact terms (names, dates) and the dense retriever finds paraphrases.
    Reciprocal Rank Fusion combines the rankings without needing comparable scores:

        RRF(d) = sum_r 1 / (rrf_k + rank_r(d))

    A chunk ranked high by any retriever gets a high fused score, and one ranked
    high by both gets the highest.

    Parameters
    ----------
    contexts : pandas.DataFrame
        Internal collection (id, title, text)
    retrievers : list of Retriever
        Already indexed base retrievers (e.g. BM25 and dense)
    candidates : int, default=50
        Chunks retrieved by each base retriever before fusing
    rrf_k : int, default=60
        RRF smoothing constant (60 is the usual value)
    """

    def __init__(
        self, contexts, retrievers: list[Retriever], candidates: int = 50, rrf_k: int = 60
    ):
        self.retrievers = retrievers
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.name = 'hybrid'
        super().__init__(contexts)

    def index(self) -> None:
        pass  # the base retrievers are already indexed

    def search_batch(self, queries: list[str], k: int = 5) -> list[list[tuple[str, float]]]:
        rankings = [r.search_batch(queries, k=self.candidates) for r in self.retrievers]
        fused = []
        for per_query in zip(*rankings):  # one ranking per base retriever for this query
            scores = defaultdict(float)
            for ranking in per_query:
                for rank, (doc_id, _) in enumerate(ranking, start=1):
                    scores[doc_id] += 1 / (self.rrf_k + rank)
            fused.append(sorted(scores.items(), key=lambda item: item[1], reverse=True)[:k])
        return fused

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        return self.search_batch([query], k)[0]
