"""Prompts without retrieval (sin RAG): the model answers with its internal knowledge."""

import pandas as pd

from rag_question_answering.prompting.base import BasePrompt, format_answer


# Prompting strategy -> (template under prompts/, abstention allowed, chain-of-thought)
VARIANTS = {
    'zeroshot': ('norag_zeroshot.md', False, False),  # zero-shot sin restricciones
    'abstain': ('norag_abstain.md', True, False),  # zero-shot con abstención
    'fewshot': ('norag_abstain.md', True, False),  # few-shot (ejemplos de train) con abstención
    'cot': ('norag_cot.md', True, True),  # chain-of-thought (zero-shot) con abstención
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
    examples : pandas.DataFrame, optional
        Questions with `question` and `answer` columns used as demonstrations
        in the 'fewshot' variant (take them from train, never from dev/test)
    """

    def __init__(
        self,
        variant: str = 'abstain',
        output: str = 'structured',
        examples: pd.DataFrame | None = None,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f'Unknown variant {variant}. Choose from {list(VARIANTS)}')
        if variant == 'fewshot' and examples is None:
            raise ValueError('The fewshot variant needs examples')
        template, abstain, cot = VARIANTS[variant]
        self.variant, self.output, self.examples = variant, output, examples
        self.system = self.system_message(template, output, abstain, cot)

    def build(self, question: str, **kwargs) -> list[dict]:
        """Build system message, optional demonstrations and the user question."""
        messages = [self.system]
        if self.variant == 'fewshot':
            for row in self.examples.itertuples():
                answer = row.answer if pd.notna(row.answer) else None
                messages.append({'role': 'user', 'content': row.question})
                messages.append(
                    {'role': 'assistant', 'content': format_answer(answer, self.output)}
                )
        messages.append({'role': 'user', 'content': question})
        return messages
