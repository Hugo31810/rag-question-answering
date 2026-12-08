"""Shared chat-prompt base class.

Each prompt lives in prompts/ as a complete Markdown file (role, task, constraints
and output format), exactly as the model receives it. The output format must match
the parser used by QAClient, so there is one file per output family:

    <name>_text.md -> free text ('unanswerable' = abstention)
    <name>_json.md -> JSON {"answer": ...} for output='parser' or 'structured'
"""

from abc import ABC, abstractmethod

from rag_question_answering.config import PROMPTS_DIR


# Output modes (Tema 2, Estructuración de salidas):
#   text       -> texto libre, interpretado después ("unanswerable" = abstención)
#   parser     -> se pide JSON en el prompt y se valida después con Pydantic (output parser)
#   structured -> salida estructurada con el esquema (decodificación restringida en Ollama)
OUTPUT_MODES = ['text', 'parser', 'structured']
ABSTAIN_TEXT = 'unanswerable'


def load_prompt(name: str, output: str) -> str:
    """
    Read the complete system prompt `prompts/<name>_<text|json>.md`.

    Parameters
    ----------
    name : str
        Prompt name, e.g. 'norag_cot'
    output : str
        One of OUTPUT_MODES: 'text' reads the _text file, 'parser' and
        'structured' read the _json file

    Returns
    -------
    str
        Prompt text with surrounding whitespace stripped
    """
    suffix = 'text' if output == 'text' else 'json'
    return (PROMPTS_DIR / f'{name}_{suffix}.md').read_text(encoding='utf-8').strip()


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
