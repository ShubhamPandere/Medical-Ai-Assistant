from core._pipeline_common import get_llm
from typing import List

def extract_and_normalize_entities(text: str) -> List[str]:
    """Extracts symptoms and maps them to formal medical terms."""
    llm = get_llm("groq")
    if not llm: return []

    system_prompt = (
        "You are a clinical expert. Extract all medical symptoms from the transcript "
        "and map them to formal clinical terminology used in medical databases. "
        "Example: 'sour mouth' -> 'Acid Reflux', 'stomach ache' -> 'Abdominal pain'. "
        "Return ONLY a comma-separated list of the FORMAL terms. "
        "If none, return 'None'."
    )
    
    try:
        response = llm.invoke([
            ("system", system_prompt),
            ("human", f"Transcript: {text}")
        ])
        content = response.content.strip()
        if content.lower() == "none": return []
        return [e.strip() for e in content.split(",") if e.strip()]
    except Exception as e:
        print(f"Extraction Error: {e}")
        return []
