from core._pipeline_common import generate_medical_report, get_llm
from core.schemas import MedicalReport

def run_cot_pipeline(text: str):
    # We ask the LLM to think first, then provide the structured report
    system_msg = (
        "You are an expert Clinical Diagnostician. Use a Chain-of-Thought approach.\n"
        "1. Analyze symptoms and cluster them.\n"
        "2. Check for red flags. Only include them if explicitly stated.\n"
        "3. Rank differential diagnoses based strictly on evidence.\n"
        "4. Formulate specific, targeted follow-up questions to rule out the top diagnoses.\n\n"
        "IMPORTANT: If thought_process is used, keep it brief and high level. Do not reveal hidden chain-of-thought."
    )
    
    # We use the standard structured generator with our specialized CoT system prompt
    report = generate_medical_report(text, "cot", system_msg_override=system_msg)
    
    # Since generate_medical_report uses with_structured_output, the LLM 
    # should already be filling the fields. We will ensure the clinical_summary 
    # doesn't contain the reasoning logic.
    
    # If the LLM put reasoning in the summary, we'll try to move it
    if "Internal Reasoning" in report.clinical_summary or "Reasoning:" in report.clinical_summary:
        parts = report.clinical_summary.split("Structured Medical Report", 1)
        if len(parts) > 1:
            report.thought_process = parts[0].strip()
            report.clinical_summary = parts[1].strip()
        else:
            # Fallback if delimiter is missing
            report.thought_process = report.clinical_summary
            report.clinical_summary = "See structured report below."
            
    return report
