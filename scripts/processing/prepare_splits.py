"""Split questions.json into train/dev/test stratified by question type.

The question type (internal / external / adversarial / unanswerable) is derived
from the null pattern of `answer` and `context`, so each split keeps the same
proportion of questions that must be answered from the collection, from external
sources or not answered at all.

  - train: small pool for few-shot demonstrations and threshold calibration
  - dev:   comparison and selection of approaches
  - test:  final evaluation of the selected approach only
"""

from sklearn.model_selection import train_test_split

from rag_question_answering.config import PROCESSED_DATA_DIR, SEED
from rag_question_answering.dataset import load_raw_questions


TRAIN_FRAC, DEV_FRAC = 0.10, 0.45  # test = remaining 0.45


def main() -> None:
    """Load the raw questions, split them and save data/processed/{split}.json."""
    df = load_raw_questions()
    print(f'Loaded {len(df)} questions')
    print(df['qtype'].value_counts().to_string())
    print('-' * 40)

    train_df, rest_df = train_test_split(
        df, train_size=TRAIN_FRAC, random_state=SEED, stratify=df['qtype']
    )
    dev_df, test_df = train_test_split(
        rest_df,
        train_size=DEV_FRAC / (1 - TRAIN_FRAC),
        random_state=SEED,
        stratify=rest_df['qtype'],
    )

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, split in [('train', train_df), ('dev', dev_df), ('test', test_df)]:
        path = PROCESSED_DATA_DIR / f'{name}.json'
        split.to_json(path, orient='records', indent=2, force_ascii=False)
        dist = split['qtype'].value_counts(normalize=True).round(2).to_dict()
        print(f'{name:>5}: {len(split):>5} questions -> {path.name}  {dist}')

    print('-' * 40)
    print('Done!')


if __name__ == '__main__':
    main()
