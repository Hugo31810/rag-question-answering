"""Evaluation of answer quality, abstention, retrieval and cost.

Answer metrics follow the official SQuAD v2 evaluation: answers are normalised
(lowercase, no punctuation, no articles, collapsed whitespace) before computing
Exact Match and token-level F1. When the reference answer is null, the only
correct prediction is to abstain (prediction None).
"""

import re
import string
from collections import Counter

import numpy as np
import pandas as pd

from rag_question_answering.config import RESULTS_DIR


# ---------------------------------------------------------------------------
# Answer quality (SQuAD v2 style)
# ---------------------------------------------------------------------------


def is_missing(value) -> bool:
    """True for None/NaN (abstention or null reference), robust to pandas dtypes."""
    return value is None or (isinstance(value, float) and np.isnan(value))


def normalize_answer(text: str) -> str:
    """Lowercase, remove punctuation, articles and extra whitespace."""
    text = text.lower()
    text = ''.join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r'\b(a|an|the)\b', ' ', text)
    return ' '.join(text.split())


def exact_match(pred: str | None, gold: str | None) -> float:
    """1.0 if prediction and reference match after normalisation (both None counts)."""
    if is_missing(gold) or is_missing(pred):
        return float(is_missing(gold) and is_missing(pred))
    return float(normalize_answer(str(pred)) == normalize_answer(str(gold)))


def f1_score(pred: str | None, gold: str | None) -> float:
    """Token-level F1 between prediction and reference (SQuAD definition)."""
    if is_missing(gold) or is_missing(pred):
        return float(is_missing(gold) and is_missing(pred))
    pred_tokens, gold_tokens = (
        normalize_answer(str(pred)).split(),
        normalize_answer(str(gold)).split(),
    )
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision, recall = num_same / len(pred_tokens), num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def qa_metrics(df: pd.DataFrame) -> dict:
    """
    Compute answer and abstention metrics over a predictions DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        Must contain the columns `answer` (reference, may be None),
        `pred` (prediction, None when the system abstains) and `qtype`

    Returns
    -------
    dict
        em / f1 over all questions, has_ans_em / has_ans_f1 over answerable
        questions, abstention precision / recall / f1 (positive class = abstain),
        coverage (fraction of answered questions) and em per question type
    """
    gold, pred = df['answer'].tolist(), df['pred'].tolist()
    em = np.array([exact_match(p, g) for p, g in zip(pred, gold)])
    f1 = np.array([f1_score(p, g) for p, g in zip(pred, gold)])

    has_ans = np.array([not is_missing(g) for g in gold])
    abstained = np.array([is_missing(p) for p in pred])
    should_abstain = ~has_ans

    tp = (abstained & should_abstain).sum()
    abst_precision = tp / abstained.sum() if abstained.sum() else 0.0
    abst_recall = tp / should_abstain.sum() if should_abstain.sum() else 0.0
    abst_f1 = (
        2 * abst_precision * abst_recall / (abst_precision + abst_recall)
        if abst_precision + abst_recall
        else 0.0
    )

    metrics = {
        'n': len(df),
        'em': em.mean(),
        'f1': f1.mean(),
        'has_ans_em': em[has_ans].mean() if has_ans.any() else np.nan,
        'has_ans_f1': f1[has_ans].mean() if has_ans.any() else np.nan,
        'abstain_precision': abst_precision,
        'abstain_recall': abst_recall,
        'abstain_f1': abst_f1,
        'coverage': 1 - abstained.mean(),
    }
    qtypes = df['qtype'].to_numpy()
    for qtype in sorted(set(qtypes)):
        metrics[f'em_{qtype}'] = em[qtypes == qtype].mean()
    return metrics


# ---------------------------------------------------------------------------
# Retrieval quality (Tema 4, Evaluación de la recuperación)
# ---------------------------------------------------------------------------


def parse_retrieved(retrieved_ids) -> list[list[str]]:
    """Turn the '|'-joined `retrieved_ids` column into lists of chunk ids."""
    return [ids.split('|') if isinstance(ids, str) and ids else [] for ids in retrieved_ids]


def gold_ranks(gold_ids: list, retrieved: list[list[str]]) -> list[int | None]:
    """Position (1-based) of the gold chunk in each ranking; None if not retrieved or no gold."""
    return [
        None if is_missing(g) or g not in r else r.index(g) + 1 for g, r in zip(gold_ids, retrieved)
    ]


def retrieval_metrics(gold_ids: list, retrieved: list[list[str]], ks=(1, 3, 5, 10)) -> dict:
    """
    Hit Rate@K, MRR and NDCG@K over the questions with a gold chunk.

    Each question has a single relevant chunk, so several metrics of Tema 4
    collapse: Recall@K = Hit Rate@K, MAP = MRR, and Precision@K = Hit Rate@K / K
    adds no information. With binary relevance, NDCG@K = 1 / log2(rank + 1).
    Questions without gold chunk (external, unanswerable) are ignored, and K
    values larger than the number of retrieved chunks are skipped.

    Parameters
    ----------
    gold_ids : list of str or None
        Gold chunk id for each question
    retrieved : list of list of str
        Ranked chunk ids returned by the retriever for each question
    ks : tuple of int
        Cut-offs K

    Returns
    -------
    dict
        hit_rate@K for each K, mrr and ndcg@K for the largest K
    """
    has_gold = [not is_missing(g) for g in gold_ids]
    if not any(has_gold):
        return {}
    ranks = [rk for rk, h in zip(gold_ranks(gold_ids, retrieved), has_gold) if h]
    max_k = max(len(r) for r in retrieved)
    ks = [k for k in ks if k <= max_k] or [max_k]

    metrics = {f'hit_rate@{k}': np.mean([rk is not None and rk <= k for rk in ranks]) for k in ks}
    metrics['mrr'] = np.mean([1 / rk if rk else 0.0 for rk in ranks])
    k = ks[-1]
    metrics[f'ndcg@{k}'] = np.mean([1 / np.log2(rk + 1) if rk and rk <= k else 0.0 for rk in ranks])
    return metrics


# ---------------------------------------------------------------------------
# Component diagnosis (Tema 4, Evaluación de los componentes)
# ---------------------------------------------------------------------------


def component_metrics(df: pd.DataFrame) -> dict:
    """
    Locate failures of a RAG system on the questions with answer and gold chunk (internal).

    em_given_hit: EM when the gold chunk was in the context -> quality of the
    generator/prompt. em_given_miss: EM when it was not -> what the model answers
    from its internal knowledge. answer_in_context: fraction of answered questions
    whose (normalised) answer appears in the retrieved chunks, a cheap proxy of
    faithfulness for short answers (column `pred_in_context` written by llm_rag.py).

    Parameters
    ----------
    df : pandas.DataFrame
        Predictions with `answer`, `pred`, `context` and `retrieved_ids`

    Returns
    -------
    dict
        em_given_hit, em_given_miss, n_hit, n_miss and answer_in_context
    """
    metrics = {}
    gold_df = df[
        [not (is_missing(a) or is_missing(c)) for a, c in zip(df['answer'], df['context'])]
    ]
    if len(gold_df):
        ranks = gold_ranks(gold_df['context'].tolist(), parse_retrieved(gold_df['retrieved_ids']))
        hit = np.array([rk is not None for rk in ranks])
        em = np.array([exact_match(p, g) for p, g in zip(gold_df['pred'], gold_df['answer'])])
        metrics |= {
            'n_hit': int(hit.sum()),
            'n_miss': int((~hit).sum()),
            'em_given_hit': em[hit].mean() if hit.any() else np.nan,
            'em_given_miss': em[~hit].mean() if (~hit).any() else np.nan,
        }
    if 'pred_in_context' in df:
        answered = df[[not is_missing(p) for p in df['pred']]]
        values = pd.to_numeric(answered['pred_in_context'], errors='coerce')
        metrics['answer_in_context'] = values.mean() if len(values) else np.nan
    return metrics


def answer_in_context(pred: str | None, passages: list[dict]) -> bool | None:
    """True if the normalised prediction appears in the normalised retrieved chunks."""
    if is_missing(pred):
        return None
    context = normalize_answer(' '.join(p['text'] for p in passages))
    return normalize_answer(str(pred)) in context


# ---------------------------------------------------------------------------
# Cost (Tema 4: recuperación + construcción del contexto + generación)
# ---------------------------------------------------------------------------

COST_COLUMNS = ['retrieval_s', 'latency_s', 'input_tokens', 'output_tokens', 'llm_calls']


def cost_metrics(df: pd.DataFrame) -> dict:
    """
    Mean cost per question.

    `retrieval_s` is the time spent retrieving and building the context and
    `latency_s` the generation time; `total_s` adds both.
    """
    metrics = {f'mean_{col}': df[col].mean() for col in COST_COLUMNS if col in df}
    if 'retrieval_s' in df and 'latency_s' in df:
        metrics['mean_total_s'] = (df['retrieval_s'] + df['latency_s']).mean()
    return metrics


def all_metrics(df: pd.DataFrame) -> dict:
    """Answer, abstention, retrieval, component and cost metrics in one dict."""
    metrics = qa_metrics(df)
    if 'retrieved_ids' in df:
        metrics |= retrieval_metrics(df['context'].tolist(), parse_retrieved(df['retrieved_ids']))
        if 'pred' in df:
            metrics |= component_metrics(df)
    return metrics | cost_metrics(df)


# ---------------------------------------------------------------------------
# Persistence and reporting
# ---------------------------------------------------------------------------


def model_slug(model_name: str) -> str:
    """Flatten a model ID into a path segment, e.g. 'qwen2.5:3b' -> 'qwen2-5-3b'."""
    return re.sub(r'[^a-z0-9]+', '-', model_name.lower()).strip('-')


def save_predictions(df: pd.DataFrame, experiment_name: str, split_name: str) -> None:
    """Save predictions to results/<experiment_name>/<split_name>.csv."""
    experiment_dir = RESULTS_DIR / experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    output_path = experiment_dir / f'{split_name}.csv'
    df.to_csv(output_path, index=False)
    print(f'Saved predictions to {output_path}')


def load_predictions(path) -> pd.DataFrame:
    """Load a predictions CSV restoring empty answers/predictions as None."""
    df = pd.read_csv(path, keep_default_na=False, na_values=[''])
    df = df.astype(object).where(df.notna(), None)
    for col in COST_COLUMNS:
        if col in df:
            df[col] = pd.to_numeric(df[col])
    return df


def print_experiment_summary(metrics: dict, experiment_name: str, split_name: str) -> None:
    """Print a compact summary of the metrics of one experiment."""
    print('=' * 70)
    print(f'EXPERIMENT SUMMARY: {experiment_name} [{split_name}]')
    print('=' * 70)
    for name, value in metrics.items():
        print(f'{name:>22}: {value:.4f}' if isinstance(value, float) else f'{name:>22}: {value}')
    print('=' * 70)