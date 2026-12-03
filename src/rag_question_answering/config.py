"""Project paths and global configuration."""

from pathlib import Path


# Find project root (where pyproject.toml is located)
PROJECT_ROOT = Path(__file__).parents[2]

# Data directories
DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
INTERIM_DATA_DIR = DATA_DIR / 'interim'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'

# Raw files provided with the assignment
QUESTIONS_FILE = RAW_DATA_DIR / 'questions_train.json'
CONTEXTS_FILE = RAW_DATA_DIR / 'contexts.json'

# Models directories
MODELS_DIR = PROJECT_ROOT / 'models'
CUSTOM_MODELS_DIR = MODELS_DIR / 'custom'

# Prompt templates directory
PROMPTS_DIR = PROJECT_ROOT / 'prompts'

# Results directory
RESULTS_DIR = PROJECT_ROOT / 'results'

# Reproducibility
SEED = 42

# Default models (change here to affect every experiment)
DEFAULT_LLM = 'qwen2.5:3b-instruct-q4_K_M'
DEFAULT_JUDGE_LLM = 'qwen2.5:3b'
DEFAULT_EMBEDDING_MODEL = 'sentence-transformers/all-mpnet-base-v2'  # bi-encoder visto en clase
DEFAULT_RERANKER = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
