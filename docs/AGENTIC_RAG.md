# 🤖 Agentic Search

The **Agentic RAG** route is the "smartest" mode in the app. Instead of just searching a database, the AI actually thinks about whether it needs more information.

## How it works
1.  **Thinking**: The AI reads the patient's symptoms.
2.  **Choosing Tools**: If the case involves something it doesn't fully know (like a new drug), it uses a tool called `search_medical_web`.
3.  **Searching**: This tool hits the web (via Tavily) but filters for only the most trusted sources like MedlinePlus, CDC, and WHO.
4.  **Reporting**: It combines what it found on the web with the patient's transcript to give you a complete analysis.

## Key Features
- **Smart Queries**: It doesn't just search the whole transcript. It extracts the 5-6 most important keywords first.
- **Trusted Sources Only**: It ignores blogs and forums and only looks at official health sites.
- **Fast**: Because it runs on Groq, the "Thinking" part happens almost instantly.
