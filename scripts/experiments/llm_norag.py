"""Modelo de lenguaje sin recuperación (sin RAG): línea base del sistema.

Measures how much the model knows with its internal knowledge and how well it
abstains when it does not know. Prompting strategies (Tema 2, Ingeniería de prompts):
zeroshot, abstain (zero-shot con abstención), fewshot and cot (chain-of-thought).

Usage:
    python scripts/experiments/llm_norag.py --prompt zeroshot
    python scripts/experiments/llm_norag.py --prompt abstain --output parser --model gemma3:1b
    python scripts/experiments/llm_norag.py --prompt fewshot --limit 100

WARNING: Test set results should ONLY be examined after selecting the best
approach based on dev set performance.
"""

import argparse

from rag_question_answering import evaluation
from rag_question_answering.config import DEFAULT_LLM, SEED
from rag_question_answering.dataset import QADataset
from rag_question_answering.llm.inference import QAClient
from rag_question_answering.prompting.base import OUTPUT_MODES
from rag_question_answering.prompting.norag import VARIANTS, NoRAGPrompt


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--prompt', choices=list(VARIANTS), default='abstain')
    parser.add_argument('--output', choices=OUTPUT_MODES, default='structured')
    parser.add_argument('--model', default=DEFAULT_LLM)
    parser.add_argument('--split', choices=['dev', 'test'], default='dev')
    parser.add_argument('--limit', type=int, default=None, help='only the first N questions')
    parser.add_argument('--n-shots', type=int, default=4)
    parser.add_argument('--concurrency', type=int, default=4)
    return parser.parse_args()


def main():
    """Run inference without retrieval on one split and evaluate."""
    args = parse_args()
    dataset = QADataset()
    df = dataset.split(args.split, args.limit).copy()

    examples = None
    if args.prompt == 'fewshot':
        # Balanced demonstrations from train: with answer and with abstention
        examples = (
            dataset.train.groupby(dataset.train['answer'].isna(), group_keys=False)
            .apply(lambda g: g.sample(args.n_shots // 2, random_state=SEED))
            .sample(frac=1, random_state=SEED)
        )
    prompt = NoRAGPrompt(args.prompt, output=args.output, examples=examples)
    client = QAClient(
        args.model, output=args.output, cot=args.prompt == 'cot', max_concurrency=args.concurrency
    )

    print('=' * 70 + f'\nPROCESSING {args.split.upper()} SET ({len(df)} questions)\n' + '=' * 70)
    outputs = client.generate([prompt.build(q) for q in df['question']])
    for col in outputs[0]:
        df[col] = [o[col] for o in outputs]
    df['model'] = client.model_name

    experiment = f'norag-{args.prompt}-{args.output}-{evaluation.model_slug(args.model)}'
    evaluation.save_predictions(df, experiment, args.split)
    evaluation.print_experiment_summary(evaluation.all_metrics(df), experiment, args.split)


if __name__ == '__main__':
    main()
