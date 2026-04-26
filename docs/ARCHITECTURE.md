# 🏗️ Architecture

Here is how the system handles a consultation transcript.

## The Routing Logic
When you paste a transcript into the app, the code in `orchestrator.py` looks at the text and decides which "reasoning route" to take. It cleans up the text (removing "um," "uh," etc.) and then sends it to one of these 5 paths:

1.  **Few-Shot**: Best for simple, everyday cases. It uses a few clear examples to guide the AI.
2.  **Chain-of-Thought (CoT)**: For when you want to see the "Thinking" behind the report. It makes the AI brainstorm before giving the final answer.
3.  **Vector RAG**: This searches through a medical encyclopedia PDF to find relevant paragraphs and evidence.
4.  **Agentic RAG**: A "smart" mode where the AI can decide to search the web (CDC, MedlinePlus) if it doesn't have enough info locally.
5.  **Graph-RAG**: Uses a structured Knowledge Graph of common diseases and symptoms. It's very predictable and accurate because it follows real connections.

## The UI
The app is built with Streamlit. We used a dark, modern theme with "Glass" cards to keep the information organized and easy to read.
