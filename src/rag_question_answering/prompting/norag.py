"""Prompts without retrieval (sin RAG): the model answers with its internal knowledge."""

from rag_question_answering.prompting.base import BasePrompt, available_prompts, load_prompt


# Every .md in prompts/ is a prompting strategy, except the RAG and judge prompts:
# zeroshot, abstain (con abstención), fewshot (6 ejemplos de train), cot (chain-of-thought)...
# To add a strategy, create prompts/<name>.md (and prompts/json/<name>.md for JSON outputs).
VARIANTS = available_prompts(exclude=('rag', 'judge'))


class NoRAGPrompt(BasePrompt):
    """
    Prompt builder for a language model without retrieval.

    Parameters
    ----------
    variant : str
        Prompt name: reads prompts/<variant>.md (or prompts/json/<variant>.md)
    output : str, default='structured'
        Output mode, one of OUTPUT_MODES (must match the QAClient)
    """

    def __init__(self, variant: str = 'abstain', output: str = 'structured') -> None:
        self.variant, self.output = variant, output
        self.cot = variant.startswith('cot')  # chain-of-thought prompts end with "Answer: ..."
        self.system = {'role': 'system', 'content': load_prompt(variant, output)}

    def build(self, question: str, **kwargs) -> list[dict]:
        """System message with the complete prompt and the user question."""
        return [self.system, {'role': 'user', 'content': question}]
