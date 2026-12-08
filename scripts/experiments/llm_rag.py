"""Generación aumentada por recuperación (RAG) sobre la colección interna de párrafos.

Usage:
    python scripts/experiments/llm_rag.py --retriever bm25 --k 3
    python scripts/experiments/llm_rag.py --retriever dense --k 5 --threshold 0.4

TODO (S3):
  - Add hybrid / rerank retrievers once implemented.
  - Calibrate --threshold on train (or dev) with the top-1 scores stored by
    retrieval_eval.py: below the threshold the system abstains without calling the LLM
    (saves cost and avoids answering from irrelevant paragraphs).
  - Compare k = 1, 3, 5 (quality vs. input tokens).

WARNING: Test set results should ONLY be examined after selecting the best
approach based on dev set performance.
"""

import argparse
from time import perf_counter

from rag_question_answering import evaluation
from rag_question_answering.config import DEFAULT_LLM
from rag_question_answering.dataset import QADataset
from rag_question_answering.llm.inference import QAClient
from rag_question_answering.prompting.base import OUTPUT_MODES
from rag_question_answering.prompting.rag import RAGPrompt
from rag_question_answering.retrieval import RETRIEVERS, get_retriever


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--retriever', choices=RETRIEVERS, default='bm25')
    parser.add_argument('--k', type=int, default=3)
    parser.add_argument('--threshold', type=float, default=None)
    parser.add_argument('--output', choices=OUTPUT_MODES, default='structured')
    parser.add_argument('--model', default=DEFAULT_LLM)
    parser.add_argument('--split', choices=['dev', 'test'], default='dev')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--concurrency', type=int, default=4)
    args = parser.parse_args()

    dataset = QADataset()
    df = dataset.split(args.split, args.limit).copy()
    retriever = get_retriever(args.retriever, dataset.contexts)
    prompt = RAGPrompt(output=args.output)
    client = QAClient(
        args.model, output=args.output, cot=prompt.cot, max_concurrency=args.concurrency
    )

    # Retrieval + context construction (timed: part of the cost of the system)
    start = perf_counter()
    results = retriever.search_batch(df['question'].tolist(), k=args.k)
    passages = [[dataset.context_by_id[i] for i, _ in r] for r in results]
    df['retrieval_s'] = (perf_counter() - start) / len(df)  # mean time per question
    df['retrieved_ids'] = ['|'.join(i for i, _ in r) for r in results]
    df['top1_score'] = [r[0][1] for r in results]

    # Candidates below the relevance threshold are filtered: abstain without calling the LLM
    send = (
        df['top1_score'] >= args.threshold
        if args.threshold is not None
        else df['top1_score'].notna()
    )
    batch = [prompt.build(q, passages=p) for q, p, s in zip(df['question'], passages, send) if s]
    outputs = iter(client.generate(batch)) if batch else iter([])
    abstain = {
        'pred': None,
        'raw_output': '',
        'latency_s': 0.0,
        'input_tokens': 0,
        'output_tokens': 0,
        'llm_calls': 0,
    }
    rows = [next(outputs) if s else abstain for s in send]
    for col in abstain:
        df[col] = [r[col] for r in rows]
    df['model'] = client.model_name
    # Faithfulness proxy: is the (short) answer literally supported by the retrieved chunks?
    df['pred_in_context'] = [
        evaluation.answer_in_context(p, ps) for p, ps in zip(df['pred'], passages)
    ]

    thr = f'-thr{args.threshold}' if args.threshold is not None else ''
    experiment = (
        f'rag-{retriever.name}-k{args.k}{thr}-{args.output}-{evaluation.model_slug(args.model)}'
    )
    evaluation.save_predictions(df, experiment, args.split)
    evaluation.print_experiment_summary(evaluation.all_metrics(df), experiment, args.split)


if __name__ == '__main__':
    main()
