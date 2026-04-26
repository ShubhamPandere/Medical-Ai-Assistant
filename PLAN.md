# Medical Assistant Roadmap: Dataset Choice + Modular RAG/Agent/KG Architecture

## Summary
For your 2-week timeline, the best downstream target is **medical triage + differential diagnosis support**, not dialog generation.  
That makes **DDXPlus** a much better fit than MedDialog-EN for your current use case.

My recommendation is:
- Use **DDXPlus** as the main supervised dataset for symptom-to-diagnosis / triage behavior.
- Keep your ASR + translation pipeline.
- Build **separate modular pipelines** for Few-shot, CoT, RAG, Agentic RAG, and KG-RAG.
- Add a **router/orchestrator** on top that chooses the best path per input instead of forcing one single approach for everything.

## Key Changes
### 1. Dataset choice
- **DDXPlus is open source on Hugging Face** under `cc-by-4.0`.
- It is directly downloadable and already formatted for tabular/clinical reasoning tasks.
- Why it fits your task:
  - It contains `AGE`, `SEX`, `PATHOLOGY`, `EVIDENCES`, and `DIFFERENTIAL_DIAGNOSIS`.
  - That maps well to your assistant because your transcript can be converted into a symptom/evidence representation.
  - It is better for:
    - triage
    - disease ranking
    - follow-up question generation
    - structured diagnosis support
  - It is not ideal for open-ended dialog generation, which is why it is better than MedDialog for your project.

### 2. How to use DDXPlus in your use case
- Do **not** use it as a chat corpus.
- Use it as a **supervised reasoning dataset**:
  - input: patient transcript or symptom summary
  - target: pathology / differential diagnosis / follow-up questions / triage level
- Practical ways to use it:
  - fine-tune or prompt-tune a small “clinical reasoning” layer
  - build few-shot exemplars from DDXPlus cases
  - train a lightweight classifier for triage or top-k diagnosis
  - use it to validate whether the assistant’s output is medically plausible

### 3. Modular architecture
Instead of one giant `rag_pipeline.py`, split into separate scripts:
- `few_shot_pipeline.py`
- `cot_pipeline.py`
- `rag_pipeline.py`
- `agentic_rag_pipeline.py`
- `graph_rag_pipeline.py`
- `orchestrator.py`

Recommended structure:
- each pipeline returns the same output schema
- one shared preprocessing module handles:
  - ASR cleanup
  - translation
  - symptom/entity extraction
- one shared evaluation module compares outputs across methods

### 4. Should everything run at once?
No.
- Do **not** make the model blindly use every strategy every time.
- That becomes messy, slower, and harder to debug.
- Better pattern:
  - the **orchestrator** decides which route to use
  - route selection can depend on:
    - transcript complexity
    - confidence of entity extraction
    - presence of red flags
    - whether the query is symptom-heavy or fact-heavy
- Example:
  - simple symptom case -> Few-shot or CoT
  - medical fact lookup -> RAG
  - uncertain / multi-hop / red-flag case -> Agentic RAG
  - disease-drug / disease-phenotype relation case -> KG-RAG

### 5. Best approach for your project
For your exact goal, the best stack is:
- **Base layer:** cleaned transcript + symptom extraction
- **Primary reasoning:** Agentic RAG
- **Structured evidence:** Graph-RAG using PrimeKG
- **Fallback baselines:** Few-shot and CoT
- **Dataset supervision:** DDXPlus

So the final product is not “one model” but a **pipeline with a router**.

## Implementation Plan
## Implementation Plan
### Phase 1: Refactor the codebase [DONE]
- [x] Extract the current notebook-style code into clean modules (`core/`, `pipelines/`, `utils/`).
- [x] Keep all methods separate and comparable.
- [x] Define one shared output schema (`MedicalReport`) for all approaches.

### Phase 2: Dataset integration [IN PROGRESS]
- [x] Create script to download DDXPlus (`scripts/load_ddxplus.py`).
- [ ] Convert it into training/evaluation examples.
- [ ] Use as few-shot exemplars and diagnostic benchmark.

### Phase 3: Agentic RAG [DONE]
- [x] Implement reflective "critique-refine" loop (`pipelines/agentic_rag_pipeline.py`).
- [x] Integrate reasoning models (DeepSeek-R1).

### Phase 4: Knowledge Graph [DONE]
- [x] Filter 1GB PrimeKG into `data/critical_kg.csv` (60MB).
- [x] Implement Graph-RAG retrieval (`pipelines/graph_rag_pipeline.py`).
  - decide whether retrieval is needed
  - call vector retrieval, web retrieval, or KG retrieval
  - critique the answer before final output
- Keep it constrained and tool-based, not fully autonomous.

### Phase 4: Graph-RAG
- Build a filtered PrimeKG subgraph index.
- Do entity linking from transcript terms to KG nodes.
- Retrieve:
  - 1-hop evidence for direct support
  - 2-hop evidence only for difficult cases
- Use this to ground:
  - symptoms to disease
  - disease to drug
  - contraindications
  - disease relationships

### Phase 5: Orchestrator
- Add a router that chooses among:
  - Few-shot
  - CoT
  - RAG
  - Agentic RAG
  - Graph-RAG
- Start with rule-based routing, not an LLM router.
- This is much easier to debug in 2 weeks.
- Later, if time remains, replace the routing rules with a small classifier or LLM-based decision layer.

## Test Plan
- Create a small evaluation set from:
  - DDXPlus cases
  - a few real or simulated transcript examples
- Compare all five pipelines on:
  - diagnosis accuracy
  - follow-up question quality
  - red-flag detection
  - hallucination rate
  - response usefulness
- Keep a simple manual scoring sheet for demo-day comparison.

## Assumptions
- You want a **clinical assistant / triage assistant**, not a fully autonomous diagnosis system.
- You want a **research prototype** that can be demonstrated in 2 weeks.
- You are okay with using **synthetic clinical data** like DDXPlus for supervised behavior learning.
- The best first deliverable is a **robust modular system**, not a single monolithic end-to-end model.

## Dataset Decision
My recommendation is:
- **Primary dataset:** DDXPlus
- **Secondary use:** MedDialog-EN only if you later want conversation style improvement
- **Not recommended as the main dataset for now:** MedDialog-EN, because your task is clinical reasoning, not dialog generation

## Download Path for DDXPlus
Use the Hugging Face dataset:
- [DDXPlus dataset](https://huggingface.co/datasets/aai530-group6/ddxplus)

You can load it with the `datasets` library from Hugging Face, and the files already include:
- `train.csv`
- `validate.csv`
- `test.csv`
- `release_conditions.json`
- `release_evidences.json`

