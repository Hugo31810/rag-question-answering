"""Retrievers over the internal collection. Heavy dependencies are imported lazily."""

RETRIEVERS = ['bm25', 'dense', 'hybrid', 'rerank']


def get_retriever(name: str, contexts):
    """
    Build a retriever by name.

    TODO S3: configure hybrid (bm25 + dense) and rerank (first stage + cross-encoder).
    """
    if name == 'bm25':
        from rag_question_answering.retrieval.bm25 import BM25Retriever

        return BM25Retriever(contexts)
    if name == 'dense':
        from rag_question_answering.retrieval.dense import DenseRetriever

        return DenseRetriever(contexts)
    if name == 'hybrid':
        from rag_question_answering.retrieval.bm25 import BM25Retriever
        from rag_question_answering.retrieval.dense import DenseRetriever
        from rag_question_answering.retrieval.hybrid import HybridRetriever

        return HybridRetriever(contexts, [BM25Retriever(contexts), DenseRetriever(contexts)])
    if name == 'rerank':
        from rag_question_answering.retrieval.bm25 import BM25Retriever
        from rag_question_answering.retrieval.rerank import RerankRetriever

        return RerankRetriever(contexts, first_stage=BM25Retriever(contexts))
    raise ValueError(f'Unknown retriever {name}. Choose from {RETRIEVERS}')
