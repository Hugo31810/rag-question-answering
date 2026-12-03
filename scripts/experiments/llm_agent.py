"""Agentic system: internal collection -> web search -> abstention.  [TODO S5]

See src/rag_question_answering/agents/router.py for the planned flow. Save predictions with
the same columns as the other experiments (pred, latency_s, input_tokens,
output_tokens, llm_calls) plus `tool_calls` and `source` (internal/web/abstain)
so that compare.ipynb can include the agent in the results table.
"""


def main():
    raise NotImplementedError('TODO S5')


if __name__ == '__main__':
    main()
