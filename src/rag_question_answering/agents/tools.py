"""Tools available to the agent.  [TODO S5]

Ideas:
  - search_internal(query): retriever over contexts.json (reuse rag_question_answering.retrieval).
  - search_web(query): external search engine at inference time, e.g. the `ddgs`
    package (DuckDuckGo, no API key) or Wikipedia's search API.
Define them with langchain_core.tools.tool so they can be bound with llm.bind_tools().
"""
