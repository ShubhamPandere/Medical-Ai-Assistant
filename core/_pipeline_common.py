from __future__ import annotations

from collections import Counter

from utils.preprocessing import extract_keywords, normalize_transcript
from core.schemas import MedicalReport
from core.config import CONFIG


def _score_from_match(text: str, patterns: list[str], fallback: float = 0.25) -> float:
    lowered = text.lower()
    hits = sum(1 for p in patterns if p in lowered)
    return min(0.95, fallback + 0.15 * hits)


def build_report(text: str, pipeline_name: str, evidence: list[str] | None = None) -> MedicalReport:
    cleaned = normalize_transcript(text)
    lowered = cleaned.lower()
    evidence = evidence or []
    keywords = extract_keywords(cleaned)

    diagnoses = []
    confidence = []
    medication = []
    follow_up = []
    red_flags = []

    patterns = [
        ("Upper respiratory infection", ["fever", "cough", "sore throat", "cold"]),
        ("Migraine", ["headache", "light sensitivity", "nausea", "throbbing"]),
        ("Gastritis / acid reflux", ["acid", "burning", "indigestion", "nausea", "stomach"]),
        ("Musculoskeletal pain", ["back pain", "joint pain", "muscle pain", "strain"]),
        ("Allergic reaction", ["rash", "itching", "swelling", "allergy"]),
    ]

    ranked = sorted(
        ((name, _score_from_match(lowered, pats)) for name, pats in patterns),
        key=lambda x: x[1],
        reverse=True,
    )

    for name, score in ranked[:3]:
        if score > 0.25:
            diagnoses.append(name)
            confidence.append(round(score, 2))

    if not diagnoses:
        diagnoses = ["Needs clinical review"]
        confidence = [0.3]

    if any(flag in lowered for flag in CONFIG.medical_red_flags):
        red_flags.append("Potential urgent symptoms detected; consider immediate clinical evaluation.")

    if "fever" in lowered:
        medication.append("Consider antipyretic/supportive care as clinically appropriate.")
    if any(k in lowered for k in ["pain", "headache", "muscle", "joint"]):
        medication.append("Analgesic/supportive treatment may be considered by a clinician.")
    if not medication:
        medication.append("Treatment should be determined by a licensed clinician.")

    if keywords:
        follow_up = [f"Can you clarify {k}?" for k in keywords[:3]]
    if not follow_up:
        follow_up = ["How long have the symptoms been present?", "Any prior medical history or medications?"]

    summary = (
        f"{pipeline_name} analysis of the transcript suggests the main symptoms involve "
        f"{', '.join(keywords[:4]) if keywords else 'unspecified symptoms'}."
    )

    if evidence:
        evidence_used = evidence
    else:
        evidence_used = [f"Observed keywords: {', '.join(keywords[:5])}" if keywords else "No strong keyword evidence found."]

    return MedicalReport(
        clinical_summary=summary,
        possible_diagnoses=diagnoses,
        confidence_scores=confidence,
        medication_suggestions=medication,
        follow_up_questions=follow_up,
        red_flags=red_flags,
        evidence_used=evidence_used,
        pipeline_name=pipeline_name,
    )


def get_llm(provider: str = "groq", model_name: str | None = None):
    if provider == "groq":
        from langchain_groq import ChatGroq
        if not CONFIG.groq_api_key:
            return None
        return ChatGroq(
            api_key=CONFIG.groq_api_key,
            model=model_name or CONFIG.primary_reasoning_model,
            temperature=CONFIG.default_temperature
        )
    elif provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        if not CONFIG.google_api_key:
            return None
        return ChatGoogleGenerativeAI(
            api_key=CONFIG.google_api_key,
            model=model_name or CONFIG.secondary_reasoning_model,
            temperature=CONFIG.default_temperature
        )
    elif provider == "openrouter":
        from langchain_openai import ChatOpenAI
        if not CONFIG.open_router_api_key:
            return None
        return ChatOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=CONFIG.open_router_api_key,
            model=model_name or "meta-llama/llama-3.3-70b-instruct",
            temperature=CONFIG.default_temperature
        )
    return None


def generate_medical_report(prompt: str, pipeline_name: str, context: str = "") -> MedicalReport:
    # Logic to select the best model for the task
    if pipeline_name in ["cot", "agentic_rag"]:
        # Use GPT-OSS 120B for complex reasoning
        llm = get_llm("openrouter", CONFIG.frontier_reasoning_model) or \
              get_llm("groq", CONFIG.primary_reasoning_model)
    else:
        # Use Llama 3.3 70B for standard tasks
        llm = get_llm("groq", CONFIG.primary_reasoning_model) or \
              get_llm("google", CONFIG.secondary_reasoning_model)
    
    if llm is None:
        return build_report(prompt, pipeline_name)

    try:
        structured_llm = llm.with_structured_output(MedicalReport)
        
        system_msg = (
            "You are an expert medical assistant powered by frontier reasoning models. "
            "Analyze the provided transcript and context to generate a structured medical report. "
            "If you are a reasoning model (like DeepSeek-R1), provide your internal thinking "
            "monologue to explain how you reached the diagnosis."
        )
        
        user_msg = f"Transcript: {prompt}\n\nContext: {context}" if context else f"Transcript: {prompt}"
        
        report = structured_llm.invoke([
            ("system", system_msg),
            ("human", user_msg)
        ])
        
        if report is None:
            raise ValueError("LLM returned None for structured output")
            
        report.pipeline_name = pipeline_name
        return report
    except Exception as e:
        print(f"LLM Error in {pipeline_name}: {e}. Falling back to rule-based.")
        return build_report(prompt, pipeline_name)


def scenario_from_text(text: str) -> str:
    lowered = normalize_transcript(text).lower()
    if any(term in lowered for term in ["fever", "cough", "sore throat", "runny nose"]):
        return "respiratory"
    if any(term in lowered for term in ["headache", "nausea", "light sensitivity", "throbbing"]):
        return "neurologic"
    if any(term in lowered for term in ["abdominal", "stomach", "acid", "vomiting"]):
        return "gastrointestinal"
    if any(term in lowered for term in ["back pain", "joint pain", "muscle pain", "strain"]):
        return "musculoskeletal"
    if any(term in lowered for term in ["rash", "itching", "swelling", "allergy"]):
        return "allergic"
    return "general"


def priority_keywords(text: str, limit: int = 5) -> list[str]:
    counts = Counter(extract_keywords(text, max_keywords=20))
    return [word for word, _count in counts.most_common(limit)]
