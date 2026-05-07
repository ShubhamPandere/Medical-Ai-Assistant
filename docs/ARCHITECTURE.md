# Architecture

The system analyzes a consultation transcript through a small set of routes:

1. `few_shot`
   Uses a simple prompt scaffold for lightweight cases.
2. `cot`
   Requests a more deliberate diagnostic analysis, with only a brief high-level trace when enabled.
3. `rag`
   Retrieves grounded evidence from the indexed medical corpus before report generation.
4. `agentic_rag`
   Starts from local retrieval, then may use trusted live web search when a tool-capable LLM is available.
5. `graph_rag`
   Normalizes symptoms, traverses the medical Knowledge Graph, and synthesizes the report from graph evidence.

## Routing

`pipelines/orchestrator.py` performs route selection. The presentation-safe build uses stable heuristics:

- graph terms such as drug interactions prefer `graph_rag`
- latest/recent/rare-condition terms prefer `agentic_rag`
- explicit reasoning requests prefer `cot`
- evidence/reference requests prefer `rag`
- otherwise symptom-heavy transcripts default toward `graph_rag`, then `few_shot`

## Model policy

- Primary hosted model: `google/gemma-4-31b-it:free`
- Frontier/extraction model: pinned exact model ID, not a random free-model router
- Fallback model: Groq-hosted `llama-3.3-70b-versatile`
- Determinism-oriented defaults: `temperature=0`, `top_p=1`, fixed seed, fixed max tokens

## Important limitation

The project is designed for research/demo presentation and grounded clinical summarization, not autonomous diagnosis.
