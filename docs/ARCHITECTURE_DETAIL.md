# Technical Architecture Detail

## Core design

The project is a multi-route medical analysis pipeline rather than a single model call. Each route trades off grounding, latency, and external dependency use.

| Route | Grounding source | Strength |
| --- | --- | --- |
| `few_shot` | Prompt examples | Fast baseline |
| `cot` | Prompted reasoning | Better structured differential analysis |
| `rag` | Pinecone + embeddings | Grounded textbook-style evidence |
| `agentic_rag` | RAG + Tavily | Can incorporate latest trusted web evidence |
| `graph_rag` | Medical KG | Most explainable and presentation-friendly |

## Presentation-safe hardening choices

- Removed stale DeepSeek-specific assumptions from the runtime model policy.
- Pinned a specific hosted model ID instead of using any random free-model router.
- Added deterministic-first symptom normalization for Graph-RAG before any LLM fallback.
- Tightened RAG retrieval by increasing `top_k`, deduplicating evidence, and shortening context snippets.
- Replaced generic red-flag fallback behavior with grounded red-flag extraction from transcript text.
- Made agentic tool use degrade safely when the tool-capable model is unavailable.

## Determinism boundaries

The build is intentionally more reproducible through fixed prompts and sampling parameters, but hosted inference can still vary. In the presentation, describe the system as:

`stable by design, but not mathematically deterministic end to end`

## Known limitations

- Route selection is heuristic, not learned.
- Entity normalization still uses an LLM fallback for out-of-lexicon phrases.
- External services may affect latency or availability.
- Output should be reviewed by a clinician.
