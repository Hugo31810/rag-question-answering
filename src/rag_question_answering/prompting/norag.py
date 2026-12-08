"""Prompts without retrieval (sin RAG): the model answers with its internal knowledge."""

from rag_question_answering.prompting.base import BasePrompt, load_prompt


# Prompting strategy -> prompt file in prompts/ (without the _text/_json suffix)
VARIANTS = {
    'zeroshot': 'norag_zeroshot',  # zero-shot sin abstención
    'abstain': 'norag_abstain',  # zero-shot con abstención
    'fewshot': 'norag_fewshot',  # few-shot: 6 ejemplos de train dentro del prompt
    'cot': 'norag_cot',  # chain-of-thought con abstención
}


class NoRAGPrompt(BasePrompt):
    """
    Prompt builder for a language model without retrieval.

    Parameters
    ----------
    variant : str
        Prompting strategy, one of VARIANTS
    output : str, default='structured'
        Output mode, one of OUTPUT_MODES (must match the QAClient)
    """

    def __init__(self, variant: str = 'abstain', output: str = 'structured') -> None:
        if variant not in VARIANTS:
            raise ValueError(f'Unknown variant {variant}. Choose from {list(VARIANTS)}')
        self.variant, self.output = variant, output
        self.cot = variant == 'cot'
        self.system = {'role': 'system', 'content': load_prompt(VARIANTS[variant], output)}

    def build(self, question: str, **kwargs) -> list[dict]:
        """System message with the complete prompt and the user question."""
        return [self.system, {'role': 'user', 'content': question}]
