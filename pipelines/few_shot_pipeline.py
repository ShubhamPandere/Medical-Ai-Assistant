from __future__ import annotations

from core._pipeline_common import build_report, priority_keywords, scenario_from_text, generate_medical_report
from core.schemas import MedicalReport


FEW_SHOT_EXAMPLES = [
    {
        "input": "Patient has throbbing headache, nausea, and sensitivity to light.",
        "output": "Likely migraine with supportive treatment and hydration advice.",
    },
    {
        "input": "High fever, cough, and sore throat for three days.",
        "output": "Likely upper respiratory infection; ask about breathing difficulty and duration.",
    },
    {
        "input": "Burning stomach pain after meals with acid taste.",
        "output": "Possible gastritis or reflux; ask about triggers and NSAID use.",
    },
]


def _few_shot_evidence(text: str) -> list[str]:
    scenario = scenario_from_text(text)
    keywords = priority_keywords(text)
    evidence = [f"Scenario matched: {scenario}"]
    if keywords:
        evidence.append(f"Priority symptom keywords: {', '.join(keywords[:4])}")
    evidence.append("Compared against few-shot examples with similar symptom patterns.")
    return evidence


def run_few_shot_pipeline(text: str) -> MedicalReport:
    # Build the few-shot prompt
    prompt_lines = ["You are a medical assistant. Here are some examples of symptom analysis:"]
    for ex in FEW_SHOT_EXAMPLES:
        prompt_lines.append(f"Input: {ex['input']}\nOutput: {ex['output']}")
    
    prompt_lines.append(f"\nNow analyze this transcript: {text}")
    full_prompt = "\n\n".join(prompt_lines)
    
    return generate_medical_report(full_prompt, "few_shot")

