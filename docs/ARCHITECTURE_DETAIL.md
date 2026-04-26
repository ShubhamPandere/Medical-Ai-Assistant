# 🏗️ Technical Manifest: System Architecture & Design

## 1. The Multi-Tiered Reasoning Hierarchy
The core innovation of this project is the **Reasoning Ladder**. We don't use a "one size fits all" approach. Instead, we have 5 distinct protocols:

| Protocol | Strategy | Best Used For |
| :--- | :--- | :--- |
| **Few-Shot** | Static examples | Standard, common consultations. |
| **CoT** | Step-by-step logic | Complex cases requiring deduction. |
| **Vector RAG** | PDF Semantic Search | "Textbook" knowledge retrieval. |
| **Agentic RAG** | Autonomous Tool-Calling | Live web evidence / New drugs. |
| **Graph-RAG** | Deterministic KG Traversal | Explainable, grounded clinical facts. |

## 2. The Orchestration Layer (`orchestrator.py`)
The Orchestrator acts as a **Smart Router**. 
- **The Routing Algorithm**: It scans the transcript for "Trigger Keywords." 
    - Keywords like `appendix`, `PrimeKG`, or `Interaction` trigger the **Graph-RAG**.
    - Keywords like `complex`, `uncertain`, or `research` trigger the **Agentic RAG**.
- **The Normalization Engine**: It handles the "Noise" in medical consultations. Using `utils/preprocessing.py`, it strips out filler words (um, uh, like) and normalizes speaker tags to ensure the LLM receives a "Pure" clinical signal.

## 3. UI Design Philosophy: The "Clinical Workspace"
We moved away from a "Chatbot" interface toward a **Professional Dashboard**.

### A. Glassmorphism & Aesthetics
- **Visual Depth**: We used `backdrop-filter: blur(10px)` and transparent slate backgrounds to create a modern "Glass" feel.
- **Color Palette**: Cobalt Blue (`#0ea5e9`) and Deep Slate (`#0f172a`) were chosen to mimic professional medical software (e.g., Epic or Cerner).

### B. Information Organization
- **Split-View Cards**: We use a two-column layout. The left column focuses on the **Clinical Narrative** (Summary & Red Flags), while the right column focuses on **Hard Data** (Diagnoses & Confidence Scores).
- **Responsive Elements**: We implemented `max-height` and custom scrollbars to ensure that long clinical reasoning logs don't clutter the main dashboard.
- **Reasoning Monologue**: The "Thinking Step" is collapsed by default, allowing the doctor to see the final answer first while keeping the "Evidence" one click away.

## 4. Audio & Multi-Lingual Pipeline
The system is built for **Rural & Urban accessibility**:
- **Whisper Integration**: We use `openai-whisper` (via the Groq API) to transcribe audio consultations.
- **Language Markers**: The `infer_language_hint` function in `utils/preprocessing.py` detects markers for **Hindi, Marathi, and Bengali**.
- **Translation Hook**: The system is designed to translate regional consultations into English before the LLM processing, then provide the diagnosis in the target language if required.

## 5. Security & Privacy (The "GitHub Ready" Rule)
- **Environment Isolation**: All sensitive keys are managed via `python-dotenv`.
- **Credential Protection**: We implemented a `.gitignore` that strictly masks `.env` and `Data/` folders to ensure that proprietary clinical data and API keys are never leaked to public repositories.

---

**Summary for Supervisors**: This architecture represents a robust, scalable approach to Medical AI. It combines the **Structure** of Knowledge Graphs, the **Knowledge** of Vector Databases, and the **Agency** of LLM Tool-Calling into a single, cohesive Clinical Assistant.
