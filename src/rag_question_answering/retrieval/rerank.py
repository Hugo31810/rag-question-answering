"""Búsqueda en cascada: primera etapa barata + reranking con cross-encoder (Tema 4)."""

from sentence_transformers import CrossEncoder

from rag_question_answering.config import DEFAULT_RERANKER
from rag_question_answering.retrieval.base import Retriever


class RerankRetriever(Retriever):
    """
    Retrieve candidates with a first-stage retriever and reorder them with a cross-encoder.

    The first stage (BM25, dense or hybrid) is fast but approximate. The cross-encoder
    reads each (question, chunk) pair jointly, which is more precise but too expensive
    for the whole collection, so it is only applied to the first-stage candidates.
    Its scores are comparable across questions, which makes them a good signal for
    the abstention threshold.

    Parameters
    ----------
    contexts : pandas.DataFrame
        Internal collection (id, title, text)
    first_stage : Retriever
        Already indexed retriever that proposes the candidates
    model_name : str
        Cross-encoder from sentence-transformers
    candidates : int, default=20
        Number of first-stage candidates to rerank
    """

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
        self.name = f'rerank-{first_stage.name}'
        super().__init__(contexts)

    def index(self) -> None:
        self.cross_encoder = CrossEncoder(self.model_name, max_length=512)
        self.text_by_id = {row.id: self.document_text(row) for row in self.contexts.itertuples()}

    def search_batch(self, queries: list[str], k: int = 5) -> list[list[tuple[str, float]]]:
        candidates = self.first_stage.search_batch(queries, k=self.candidates)
        pairs = [
            (q, self.text_by_id[doc_id])
            for q, cands in zip(queries, candidates)
            for doc_id, _ in cands
        ]
        scores = self.cross_encoder.predict(pairs, batch_size=64, show_progress_bar=True)

        results, start = [], 0
        for cands in candidates:
            chunk_scores = scores[start : start + len(cands)]
            start += len(cands)
            ranked = sorted(
                zip((d for d, _ in cands), chunk_scores), key=lambda x: x[1], reverse=True
            )
            results.append([(doc_id, float(score)) for doc_id, score in ranked[:k]])
        return results

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        return self.search_batch([query], k)[0]
