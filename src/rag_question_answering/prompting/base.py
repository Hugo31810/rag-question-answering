"""Shared chat-prompt base class and output-format instructions."""

import json
from abc import ABC, abstractmethod

from rag_question_answering.config import PROMPTS_DIR


# Output modes (Tema 2, Estructuración de salidas):
#   text       -> texto libre, interpretado después ("unanswerable" = abstención)
#   parser     -> se pide JSON en el prompt y se valida después con Pydantic (output parser)
#   structured -> salida estructurada con el esquema (decodificación restringida en Ollama)
OUTPUT_MODES = ['text', 'parser', 'structured']
ABSTAIN_TEXT = 'unanswerable'


def format_instructions(output: str, abstain: bool, cot: bool) -> str:
    """
    Build the `# Output format` block appended to every system prompt.

    Parameters
    ----------
    output : str
        One of OUTPUT_MODES
    abstain : bool
        Whether the prompt allows the model to abstain
    cot : bool
        Whether the model must reason before the answer (chain-of-thought)

    Returns
    -------
    str
        Output format instructions consistent with the parser used by QAClient
    """
    if output == 'text':
        if cot:
            lines = [
                'Write your brief reasoning, then a last line with the format `Answer: <answer>`.'
            ]
            if abstain:
                lines.append(f'If you abstain, the last line must be `Answer: {ABSTAIN_TEXT}`.')
        else:
            lines = ['Respond only with the answer, without any additional text.']
            if abstain:
                lines.append(f'If you abstain, respond only with `{ABSTAIN_TEXT}`.')
    else:
        schema = '{"reasoning": "...", "answer": "..."}' if cot else '{"answer": "..."}'
        lines = [f'Respond only with the JSON {schema}.']
        if abstain:
            lines.append('If you abstain, set "answer" to null.')
    return '# Output format\n' + '\n'.join(f'- {line}' for line in lines)


def format_answer(answer, output: str) -> str:
    """Write a reference answer in the output format (used for few-shot turns)."""
    if output == 'text':
        return answer if answer is not None else ABSTAIN_TEXT
    return json.dumps({'answer': answer})


class BasePrompt(ABC):
    """
    Base chat-prompt builder.

    The system message follows the prompt components seen in class (role, task,
    constraints and output format) separated with Markdown delimiters. Subclasses
    implement ``build`` to return the full chat message list.
    """

    @staticmethod
    def load(name: str) -> str:
        """
        Read and strip a template file from the prompts directory.

        Parameters
        ----------
        name : str
            Template file name under the prompts directory

        Returns
        -------
        str
            File contents with surrounding whitespace stripped
        """
        return (PROMPTS_DIR / name).read_text(encoding='utf-8').strip()

    def system_message(self, template: str, output: str, abstain: bool, cot: bool) -> dict:
        """System message: template (role, task, constraints) + output format."""
        content = f'{self.load(template)}\n\n{format_instructions(output, abstain, cot)}'
        return {'role': 'system', 'content': content}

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
