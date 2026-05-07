# Medical AI Assistant

This repository contains a research/demo clinical assistant for analyzing doctor-patient conversations. It combines Knowledge Graph retrieval, vector retrieval, optional live web search, and hosted LLM reasoning to generate structured medical reports.

## What it does

- `Graph-RAG`: Uses a structured medical graph to ground disease-symptom links.
- `Vector RAG`: Retrieves supporting evidence from the indexed medical reference corpus.
- `Agentic RAG`: Optionally searches trusted live medical sources when local evidence is not enough.
- `Audio + Transcript Input`: Accepts uploaded consultation audio or pasted transcripts.
- `Structured Output`: Produces a clinical summary, differential diagnoses, follow-up questions, grounded red flags, and evidence items.

## Setup

### 1. Install dependencies

```bash
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

Create a `.env` file in the repository root:

```env
OPEN_ROUTER_API_KEY=your_key
GROQ_API_KEY=your_key
TAVILY_API_KEY=your_key
PINECONE_API_KEY=your_key
ICD_CLIENT_ID=your_id
ICD_CLIENT_SECRET=your_secret

PRIMARY_MODEL=google/gemma-4-31b-it:free
FRONTIER_MODEL=google/gemma-4-31b-it:free
EXTRACTION_MODEL=google/gemma-4-31b-it:free
FALLBACK_MODEL=llama-3.3-70b-versatile

DEFAULT_TEMPERATURE=0
DEFAULT_TOP_P=1
DEFAULT_SEED=7
DEFAULT_MAX_TOKENS=1200
TOP_K=5
INDIC_MODEL_PATH=Data/models/indic_conformer_model
```

### 3. Build and ingest data

```bash
python scripts/build_medical_kg.py
python scripts/ingest.py
```

### 4. Run the app

```bash
streamlit run app.py
```

## Model policy

- Primary hosted model: `google/gemma-4-31b-it:free`
- Frontier/extraction model: same pinned hosted model by default
- Fallback model: `llama-3.3-70b-versatile` via Groq
- The app intentionally avoids random free-model routers for presentation stability

## Determinism notes

- The build is configured for a more reproducible demo: fixed prompt templates, `temperature=0`, `top_p=1`, fixed `seed`, fixed `max_tokens`, and stable route selection defaults.
- Hosted LLMs may still vary slightly across providers, so the correct claim is "more stable and reproducible," not "perfectly deterministic."

## Smoke test

Run the non-destructive smoke checks after installing dependencies:

```bash
python scripts/smoke_test.py
```

## Known limitations

- This is a research/demo system, not a medical device or diagnostic engine.
- Clinical quality still depends on transcript quality, retrieval quality, and external provider availability.
- Audio transcription, live search, and vector retrieval each require optional external services or local model assets.

## More info

- [Architecture](docs/ARCHITECTURE.md)
- [Technical Detail](docs/ARCHITECTURE_DETAIL.md)
- [Agentic RAG](docs/AGENTIC_RAG.md)

Always consult a licensed clinician for medical decisions.
