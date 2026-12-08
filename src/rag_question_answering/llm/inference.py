"""Cliente del modelo generador: LLM servido por Ollama en local (ChatOllama)."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field, ValidationError
from tqdm import tqdm

from rag_question_answering.prompting.base import ABSTAIN_TEXT, OUTPUT_MODES


class Answer(BaseModel):
    """Output schema: null answer means that the model abstains."""

    answer: str | None = Field(description='Concise answer of a few words, or null to abstain')


class AnswerCoT(BaseModel):
    """Output schema with the reasoning generated before the answer (chain-of-thought)."""

    reasoning: str = Field(description='Brief step-by-step reasoning')
    answer: str | None = Field(description='Concise answer of a few words, or null to abstain')


def clean_answer(answer: str | None) -> str | None:
    """Strip quotes and punctuation; empty strings and abstention markers become None."""
    if answer is None:
        return None
    cleaned = re.sub(r'^\s*answer\s*:\s*', '', answer, flags=re.IGNORECASE)  # few-shot prefix
    cleaned = cleaned.strip().strip('."\'`').strip()
    if not cleaned or cleaned.lower() in {ABSTAIN_TEXT, 'null', 'none', 'unknown'}:
        return None
    return cleaned


def parse_text(text: str, cot: bool) -> str | None:
    """
    Output parser for free text.

    If the output contains `Answer:` lines (chain-of-thought, or a model imitating
    the few-shot examples), the last one is the answer; otherwise the whole text.
    """
    matches = re.findall(r'answer\s*:\s*(.+)', text, flags=re.IGNORECASE)
    if matches:
        return clean_answer(matches[-1])
    return None if cot else clean_answer(text)


def parse_json(text: str, schema: type[BaseModel]) -> BaseModel:
    """Output parser for JSON: extract the object and validate it with the Pydantic schema."""
    match = re.search(r'\{.*\}', text, flags=re.DOTALL)
    return schema.model_validate_json(match.group(0) if match else text)


class QAClient:
    """
    Question-answering client over a local Ollama model.

    Parameters
    ----------
    model_name : str
        Ollama model tag
    output : {'text', 'parser', 'structured'}, default='structured'
        'text': free text interpreted afterwards.
        'parser': JSON requested in the prompt and validated afterwards with
        Pydantic (output parser); invalid outputs are retried `max_retries` times.
        'structured': structured output with the schema (constrained decoding).
    cot : bool, default=False
        Expect a reasoning before the answer: pass `prompt.cot` so that the
        parser always matches the prompt
    temperature : float, default=0.0
        Sampling temperature (0 = greedy decoding)
    num_predict : int, optional
        Maximum number of generated tokens
    max_retries : int, default=1
        Retries when the output parser fails (only for output='parser')
    max_concurrency : int, default=4
        Concurrent requests sent to Ollama. Use 1 to compare latencies fairly
    """

    def __init__(
        self,
        model_name: str,
        output: str = 'structured',
        cot: bool = False,
        temperature: float = 0.0,
        num_predict: int | None = None,
        max_retries: int = 1,
        max_concurrency: int = 4,
    ) -> None:
        if output not in OUTPUT_MODES:
            raise ValueError(f'Unknown output mode {output}. Choose from {OUTPUT_MODES}')
        self.model_name, self.output, self.cot = model_name, output, cot
        self.max_retries, self.max_concurrency = max_retries, max_concurrency
        self.schema = AnswerCoT if cot else Answer

        self.llm = ChatOllama(model=model_name, temperature=temperature, num_predict=num_predict)
        if output == 'structured':
            self.llm = self.llm.with_structured_output(self.schema, include_raw=True)

    def _invoke(self, messages: list[dict]) -> tuple[str | None, str, dict, int]:
        """Return (prediction, raw text, token usage, number of LLM calls)."""
        if self.output == 'structured':
            response = self.llm.invoke(messages)
            raw = response['raw']
            parsed = response['parsed']  # None if the JSON is invalid -> abstention
            pred = clean_answer(parsed.answer) if parsed is not None else None
            return pred, raw.content, raw.usage_metadata or {}, 1

        usage, calls = {'input_tokens': 0, 'output_tokens': 0}, 0
        for _ in range(self.max_retries + 1 if self.output == 'parser' else 1):
            message = self.llm.invoke(messages)
            calls += 1
            for key in usage:
                usage[key] += (message.usage_metadata or {}).get(key, 0)
            if self.output == 'text':
                return parse_text(message.content, self.cot), message.content, usage, calls
            try:
                parsed = parse_json(message.content, self.schema)
                return clean_answer(parsed.answer), message.content, usage, calls
            except (ValidationError, json.JSONDecodeError):
                continue  # retry the generation
        return None, message.content, usage, calls  # parser failed: abstention

    def _call(self, messages: list[dict]) -> dict:
        """Run one question and return the prediction with its cost."""
        start = perf_counter()
        pred, raw, usage, calls = self._invoke(messages)
        return {
            'pred': pred,
            'raw_output': raw,
            'latency_s': perf_counter() - start,
            'input_tokens': usage.get('input_tokens', 0),
            'output_tokens': usage.get('output_tokens', 0),
            'llm_calls': calls,
        }

    def generate(self, batch: list[list[dict]]) -> list[dict]:
        """
        Answer a batch of prompts preserving their order.

        Parameters
        ----------
        batch : list of list of dict
            Chat messages for each question (built by a prompt class)

        Returns
        -------
        list of dict
            One dict per question with pred, raw_output, latency_s,
            input_tokens, output_tokens and llm_calls
        """
        with ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:
            return list(tqdm(pool.map(self._call, batch), total=len(batch)))
