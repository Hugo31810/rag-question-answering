"""Shared chat-prompt base class.

Each prompt is a complete Markdown file (role, task, constraints and output
format), exactly as the model receives it. The file name is the name used in the
command line, and the output format must match the parser used by QAClient:

    --prompt cot --output text                  -> prompts/cot.md
    --prompt cot --output parser | structured   -> prompts/json/cot.md
"""

from abc import ABC, abstractmethod

from rag_question_answering.config import PROMPTS_DIR


# Output modes (Tema 2, Estructuración de salidas):
#   text       -> texto libre, interpretado después ("unanswerable" = abstención)
#   parser     -> se pide JSON en el prompt y se valida después con Pydantic (output parser)
#   structured -> salida estructurada con el esquema (decodificación restringida en Ollama)
OUTPUT_MODES = ['text', 'parser', 'structured']
ABSTAIN_TEXT = 'unanswerable'


def prompt_path(name: str, output: str):
    """`prompts/<name>.md` for free text, `prompts/json/<name>.md` for JSON outputs."""
    folder = PROMPTS_DIR if output == 'text' else PROMPTS_DIR / 'json'
    return folder / f'{name}.md'


def load_prompt(name: str, output: str) -> str:
    """
    Read a complete system prompt.

    Parameters
    ----------
    name : str
        Prompt name, i.e. the file name without .md (e.g. 'cot')
    output : str
        One of OUTPUT_MODES: 'text' reads prompts/<name>.md, 'parser' and
        'structured' read prompts/json/<name>.md

    Returns
    -------
    str
        Prompt text with surrounding whitespace stripped
    """
    path = prompt_path(name, output)
    if not path.exists():
        raise FileNotFoundError(f'Prompt not found: {path}')
    return path.read_text(encoding='utf-8').strip()


def available_prompts(exclude: tuple[str, ...] = ()) -> list[str]:
    """Names of the prompts in prompts/ (every .md file is a prompt)."""
    return sorted(p.stem for p in PROMPTS_DIR.glob('*.md') if p.stem not in exclude)


class BasePrompt(ABC):
    """
    Base chat-prompt builder.

    Attributes
    ----------
    system : dict
        System message with the complete prompt read from prompts/
    cot : bool
        Whether the prompt asks for a reasoning before the answer (chain-of-thought),
        so that QAClient knows how to parse the output
    """

    system: dict
    cot: bool = False

    @abstractmethod
    def build(self, question: str, **kwargs) -> list[dict]:
        """
        Build the chat messages for one question.

        Parameters
        ----------
        question : str
            Question to answer

        Returns
        -------
        list of dict
            Chat messages ready to be sent to the model
        """
