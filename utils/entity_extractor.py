from typing import List

from core._pipeline_common import get_llm
from core.config import CONFIG
from utils.preprocessing import normalize_transcript


SYMPTOM_ALIASES = {
    "acid reflux": ["acid reflux", "acid taste", "sour taste", "heartburn", "burning chest", "burning stomach"],
    "abdominal pain": ["stomach ache", "stomach pain", "abdominal pain", "pain abdomen", "belly pain"],
    "fever": ["fever", "high temperature", "bukhar", "jhor"],
    "cough": ["cough", "khansi"],
    "sore throat": ["sore throat", "throat pain", "gale me dard"],
    "headache": ["headache", "head pain", "migraine"],
    "nausea": ["nausea", "vomit", "vomiting", "queasy"],
    "shortness of breath": ["shortness of breath", "difficulty breathing", "breathless", "saans"],
    "chest pain": ["chest pain", "pain in chest"],
    "joint pain": ["joint pain", "knee pain", "body ache"],
    "rash": ["rash", "itching", "swelling", "allergy"],
}


def _deterministic_entities(text: str) -> List[str]:
    lowered = normalize_transcript(text).lower()
    entities: List[str] = []
    for canonical, aliases in SYMPTOM_ALIASES.items():
        if any(alias in lowered for alias in aliases):
            entities.append(canonical.title())
    return entities

def extract_and_normalize_entities(text: str) -> List[str]:
    """Extracts symptoms using deterministic normalization first, then an LLM fallback."""
    entities = _deterministic_entities(text)
    if entities:
        return entities

    llm = get_llm("groq", CONFIG.extraction_model) or get_llm("openrouter", CONFIG.fallback_model)
    if not llm:
        return []

    system_prompt = (
        "You are a clinical expert. Extract all medical symptoms from the transcript "
        "and map them to formal clinical terminology used in medical databases. "
        "Example: 'sour mouth' -> 'Acid Reflux', 'stomach ache' -> 'Abdominal pain'. "
        "Return ONLY a comma-separated list of concise FORMAL terms. "
        "If none, return 'None'."
    )
    
    try:
        response = llm.invoke([
            ("system", system_prompt),
            ("human", f"Transcript: {text}")
        ])
        content = response.content.strip()
        if content.lower() == "none":
            return []
        return [e.strip() for e in content.split(",") if e.strip()]
    except Exception as e:
        print(f"Extraction Error: {e}")
        return []
