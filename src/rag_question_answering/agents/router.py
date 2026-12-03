"""Flujo agéntico: routing entre colección interna, búsqueda web y abstención.  [TODO S5]

Related RAG strategies from Tema 4: Routing (select the retrieval source for each
question) and CRAG (evaluate the relevance of what was retrieved and correct the
retrieval, here by falling back to the web). Tema 5 (agentes) will add the details.

Planned flow (deterministic workflow first, then a tool-calling agent to compare):
  1. Retrieve from the internal collection.
  2. If the best relevance score is above a threshold calibrated on train/dev,
     answer with the RAG prompt.
  3. Otherwise call the web search tool and answer with the web snippets as context.
  4. If the generator still abstains (answer null), the system abstains.
Record the number of LLM calls and tool calls per question (cost of the agent).
"""
