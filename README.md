# 🩺 Medical AI Assistant

This is a clinical tool that helps analyze doctor-patient conversations. It uses a mix of Knowledge Graphs, AI agents, and live web search to generate organized medical reports from transcripts.

---

## 🚀 What it does

- **Graph-RAG**: Uses a structured medical graph to find common diseases based on symptoms.
- **Agentic Search**: The AI decides on its own if it needs to search the web (CDC, WHO, MedlinePlus) to find more info.
- **Transcriptions**: You can upload audio or paste a transcript, and it will summarize everything for you.
- **Clean Reports**: It gives you a clean breakdown of possible diagnoses, a plan, and any red flags to watch out for.

---

## 🛠️ How to set it up

### 1. Get your keys
You'll need a few API keys to get started:
- [Groq](https://console.groq.com/) (Main AI brain)
- [Google Gemini](https://aistudio.google.com/) (Embeddings)
- [Tavily](https://tavily.com/) (Web search)
- [Pinecone](https://pinecone.io/) (Vector database)

### 2. Install
```bash
# Clone and enter
git clone https://github.com/your-username/Medical_AI_Assistant.git
cd Medical_AI_Assistant

# Set up your environment
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Environment Config
Create a `.env` file in the root:
```env
GROQ_API_KEY=your_key
GOOGLE_API_KEY=your_key
TAVILY_API_KEY=your_key
PINECONE_API_KEY=your_key
ICD_CLIENT_ID=your_id
ICD_CLIENT_SECRET=your_secret
```

### 4. Load the Data
The app needs a few things to work properly:

#### A. Build the Graph
This creates a local `medical_kg.csv` using MedlinePlus data:
```bash
python scripts/build_medical_kg.py
```

#### B. Upload the Encyclopedia
Run this once to upload the medical knowledge to your Pinecone index:
```bash
python scripts/ingest.py
```

### 5. Run the App
```bash
streamlit run app.py
```

---

## 📂 More Info

If you want to know how the internals work, check these out:
- [Architecture](docs/ARCHITECTURE.md): How the data flows.
- [Knowledge Graph](docs/KNOWLEDGE_GRAPH.md): How the graph was built.
- [AI Agent](docs/AGENTIC_RAG.md): How the web search tool works.

*Note: This is a project for research/demo purposes. Always talk to a real doctor.*
