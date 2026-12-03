"""Búsqueda híbrida en paralelo: fusión de rankings con Reciprocal Rank Fusion.  [TODO S3]"""

from rag_question_answering.retrieval.base import Retriever


class HybridRetriever(Retriever):
    """
    Run several searches in parallel (e.g. lexical BM25 + dense bi-encoder) and
    combine their rankings with Reciprocal Rank Fusion, which does not need the
    scores to be comparable:

        RRF(d) = sum_r 1 / (k + rank_r(d)),  k = 60

    TODO (S3):
      - Retrieve `candidates` paragraphs with each base retriever.
      - Fuse the rankings with RRF (rrf_k=60 is the usual default).
      - Optionally compare RRF with a weighted sum of min-max normalised scores.
    """

    name = 'hybrid'

    def __init__(self, contexts, retrievers: list[Retriever], candidates: int = 50) -> None:
        self.retrievers = retrievers
        self.candidates = candidates
        super().__init__(contexts)

    def index(self) -> None:
        pass  # base retrievers are already indexed

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        raise NotImplementedError('TODO S3: Reciprocal Rank Fusion')
