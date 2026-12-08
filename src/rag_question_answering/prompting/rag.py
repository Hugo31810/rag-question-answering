"""RAG prompt: construcción del contexto con las fuentes recuperadas (Tema 4)."""

from rag_question_answering.prompting.base import BasePrompt, load_prompt


class RAGPrompt(BasePrompt):
    """
    Prompt builder that inserts the retrieved chunks as numbered sources.

    Sources are ordered by relevance and keep the document they come from,
    following the format seen in class ([Fuente 1] / Documento / Contenido).

    Parameters
    ----------
    output : str, default='structured'
        Output mode, one of OUTPUT_MODES (must match the QAClient)
    name : str, default='rag_abstain'
        Prompt file in prompts/ (without the _text/_json suffix)
    """

    def __init__(self, output: str = 'structured', name: str = 'rag_abstain') -> None:
        self.output = output
        self.system = {'role': 'system', 'content': load_prompt(name, output)}

    @staticmethod
    def format_context(passages: list[dict]) -> str:
        """
        Format the retrieved chunks as numbered sources.

        Parameters
        ----------
        passages : list of dict
            Retrieved paragraphs with `title` and `text` keys, sorted by relevance

        Returns
        -------
        str
            '[Source i] / Document / Content' blocks separated by blank lines
        """
        return '\n\n'.join(
            f'[Source {i}]\nDocument: {p["title"].replace("_", " ")}\nContent: {p["text"]}'
            for i, p in enumerate(passages, start=1)
        )

    def build(self, question: str, passages: list[dict] | None = None, **kwargs) -> list[dict]:
        """System message and a user message with the context and the question."""
        context = self.format_context(passages or []) or '(no sources available)'
        user = f'# Context\n{context}\n\n# Question\n{question}'
        return [self.system, {'role': 'user', 'content': user}]
