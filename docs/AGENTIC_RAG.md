# Agentic RAG

`agentic_rag` starts from local retrieval and only escalates to live search when the tool-capable model decides newer or rarer evidence is needed.

## Flow

1. Retrieve local evidence from the vector store.
2. Extract normalized clinical entities.
3. Ask the tool-capable LLM whether live search is necessary.
4. If a tool call is issued, query trusted medical domains through Tavily.
5. Generate the final structured report from transcript plus grounded context.

## Safety changes in the presentation build

- If the Groq tool-capable model is unavailable, the route now falls back cleanly instead of crashing.
- Live search is limited to trusted domains such as MedlinePlus, CDC, and WHO.
- The final report still goes through the same grounded red-flag validation path as other routes.

## Limitation

This route is the least deterministic because live web retrieval depends on current search results and provider availability.
