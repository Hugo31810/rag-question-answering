"""Búsqueda en cascada: primera etapa (BM25 o bi-encoder) + reranking con cross-encoder.  [TODO S3]"""

from rag_question_answering.config import DEFAULT_RERANKER
from rag_question_answering.retrieval.base import Retriever


class RerankRetriever(Retriever):
    """
    The first stage retrieves `candidates` chunks cheaply; the cross-encoder then
    scores each (question, chunk) pair jointly and reorders them (more precise
    but more expensive, so it is only applied to a reduced set of candidates).

    TODO (S3):
      - Load sentence_transformers.CrossEncoder(model_name).
      - Score (query, document_text) pairs for the first-stage candidates.
      - Return the k best by cross-encoder score. These scores are a good signal
        for the abstention threshold (they are comparable across questions).
    """

    name = 'rerank'

    def __init__(
        self,
        contexts,
        first_stage: Retriever,
        model_name: str = DEFAULT_RERANKER,
        candidates: int = 20,
    ) -> None:
        self.first_stage = first_stage
        self.model_name = model_name
        self.candidates = candidates
        super().__init__(contexts)

    def index(self) -> None:
        pass  # TODO S3: load the CrossEncoder here

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        raise NotImplementedError('TODO S3: cross-encoder reranking')
