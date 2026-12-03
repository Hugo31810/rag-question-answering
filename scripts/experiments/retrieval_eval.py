"""Evaluate retrievers alone (no LLM): Recall@k and MRR on questions with a gold paragraph.

Also stores the top-1 score of every question so that the relevance threshold
for abstention can be studied (questions without gold context should get low scores).

Usage:
    python scripts/experiments/retrieval_eval.py --retrievers bm25 dense
"""

import argparse
import json
from time import perf_counter

import pandas as pd

from rag_question_answering import evaluation
from rag_question_answering.config import RESULTS_DIR
from rag_question_answering.dataset import QADataset
from rag_question_answering.retrieval import RETRIEVERS, get_retriever


K_MAX = 10


def build_retrievers(names, contexts):
    """Instantiate the requested retrievers."""
    return [get_retriever(name, contexts) for name in names]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--retrievers', nargs='+', choices=RETRIEVERS, default=['bm25', 'dense'])
    parser.add_argument('--split', choices=['train', 'dev', 'test'], default='dev')
    args = parser.parse_args()

    dataset = QADataset()
    df = dataset.split(args.split)
    summary = []
    for retriever in build_retrievers(args.retrievers, dataset.contexts):
        start = perf_counter()
        results = retriever.search_batch(df['question'].tolist(), k=K_MAX)
        elapsed = perf_counter() - start

        out = df[['id', 'question', 'context', 'qtype']].copy()
        out['retrieved_ids'] = ['|'.join(i for i, _ in r) for r in results]
        out['top1_score'] = [r[0][1] for r in results]
        experiment = f'retrieval-{retriever.name}'
        evaluation.save_predictions(out, experiment, args.split)

        metrics = evaluation.retrieval_metrics(
            df['context'].tolist(), [[i for i, _ in r] for r in results]
        )
        metrics['ms_per_query'] = 1000 * elapsed / len(df)
        summary.append({'retriever': retriever.name, **metrics})

    table = pd.DataFrame(summary).round(4)
    print(table.to_string(index=False))
    (RESULTS_DIR / f'retrieval_summary_{args.split}.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
