"""Loaders for the questions and the internal collection of Wikipedia paragraphs."""

import json

import pandas as pd

from rag_question_answering.config import CONTEXTS_FILE, PROCESSED_DATA_DIR, QUESTIONS_FILE


# Question types derived from the null pattern of `answer` and `context`
#   internal      -> answer and context available: answerable with the internal collection
#   external      -> answer available but no context: needs an external source (web search)
#   adversarial   -> context available but no answer: related paragraph, must abstain
#   unanswerable  -> neither answer nor context: must abstain
QUESTION_TYPES = ['internal', 'external', 'adversarial', 'unanswerable']


def question_type(answer, context) -> str:
    """
    Classify a question according to the availability of answer and context.

    Parameters
    ----------
    answer : str or None
        Reference answer (None when no grounded answer is possible)
    context : str or None
        Identifier of the most relevant paragraph (None when not in the collection)

    Returns
    -------
    str
        One of QUESTION_TYPES
    """
    has_answer, has_context = answer is not None, context is not None
    if has_answer and has_context:
        return 'internal'
    if has_answer:
        return 'external'
    if has_context:
        return 'adversarial'
    return 'unanswerable'


def load_raw_questions() -> pd.DataFrame:
    """
    Load questions.json, assign a stable id to each question and add its type.

    Returns
    -------
    pandas.DataFrame
        Columns: id, question, answer, context, qtype
    """
    with open(QUESTIONS_FILE, encoding='utf-8') as f:
        questions = json.load(f)

    df = pd.DataFrame(questions)
    df = df.astype(object).where(df.notna(), None)  # keep nulls as None, not NaN
    df.insert(0, 'id', [f'q{i:05d}' for i in range(len(df))])
    df['qtype'] = [question_type(a, c) for a, c in zip(df['answer'], df['context'])]
    return df


def load_contexts() -> pd.DataFrame:
    """
    Load contexts.json, the internal knowledge source of the system.

    Returns
    -------
    pandas.DataFrame
        Columns: id, title, text
    """
    with open(CONTEXTS_FILE, encoding='utf-8') as f:
        contexts = json.load(f)
    return pd.DataFrame(contexts)


class QADataset:
    """
    Loader for the processed splits and the paragraph collection.

    Attributes
    ----------
    train : pandas.DataFrame
        Small pool used for few-shot examples and threshold calibration
    dev : pandas.DataFrame
        Split used to compare and select approaches
    test : pandas.DataFrame
        Held-out split, only used for the final evaluation of the selected approach
    contexts : pandas.DataFrame
        Internal collection of Wikipedia paragraphs (id, title, text)
    """

    def __init__(self) -> None:
        """Load the train/dev/test splits and the paragraph collection."""
        self.train = self._load_split('train')
        self.dev = self._load_split('dev')
        self.test = self._load_split('test')
        self.contexts = load_contexts()
        self.context_by_id = self.contexts.set_index('id').to_dict('index')

    @staticmethod
    def _load_split(name: str) -> pd.DataFrame:
        df = pd.read_json(PROCESSED_DATA_DIR / f'{name}.json', orient='records')
        return df.astype(object).where(df.notna(), None)

    def split(self, name: str, limit: int | None = None) -> pd.DataFrame:
        """
        Return one split, optionally truncated for quick iterations.

        Parameters
        ----------
        name : str
            'train', 'dev' or 'test'
        limit : int, optional
            Keep only the first `limit` questions (splits are already shuffled)

        Returns
        -------
        pandas.DataFrame
            The requested split
        """
        df = getattr(self, name)
        return df.head(limit).reset_index(drop=True) if limit else df
