"""Retrievers over the internal collection. Heavy dependencies are imported lazily."""

RETRIEVERS = ['bm25', 'dense', 'hybrid', 'rerank-bm25', 'rerank-hybrid']


def get_retriever(name: str, contexts):
    """
    Build a retriever by name.

    bm25          -> recuperación léxica
    dense         -> recuperación densa (bi-encoder)
    hybrid        -> búsqueda híbrida en paralelo: BM25 + densa fusionadas con RRF
    rerank-bm25   -> búsqueda en cascada: BM25 + cross-encoder
    rerank-hybrid -> búsqueda en cascada: híbrida + cross-encoder
    """
    if name == 'bm25':
        from rag_question_answering.retrieval.bm25 import BM25Retriever

        return BM25Retriever(contexts)
    if name == 'dense':
        from rag_question_answering.retrieval.dense import DenseRetriever

        return DenseRetriever(contexts)
    if name == 'hybrid':
        from rag_question_answering.retrieval.hybrid import HybridRetriever

        return HybridRetriever(
            contexts, [get_retriever('bm25', contexts), get_retriever('dense', contexts)]
        )
    if name.startswith('rerank-'):
        from rag_question_answering.retrieval.rerank import RerankRetriever

        return RerankRetriever(
            contexts, first_stage=get_retriever(name.removeprefix('rerank-'), contexts)
        )
    raise ValueError(f'Unknown retriever {name}. Choose from {RETRIEVERS}')
