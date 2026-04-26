from core._pipeline_common import generate_medical_report, get_llm
from core.schemas import MedicalReport

def run_cot_pipeline(text: str):
    llm = get_llm("groq")
    
    # We ask the LLM to think first, then provide the structured report
    system_msg = (
        "You are an expert Clinical Diagnostician. Use a Chain-of-Thought approach.\n"
        "1. Analyze symptoms and cluster them.\n"
        "2. Check for red flags.\n"
        "3. Rank differential diagnoses.\n"
        "4. Formulate follow-up questions.\n\n"
        "IMPORTANT: Provide your internal reasoning first, then the final report."
    )
    
    # We use the standard structured generator but we'll manually handle the thought process
    # by asking for a detailed thought field.
    report = generate_medical_report(text, "cot")
    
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
