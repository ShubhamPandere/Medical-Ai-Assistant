from core._pipeline_common import generate_medical_report, get_llm
from utils.kg_utils import get_kg
from utils.entity_extractor import extract_and_normalize_entities
from core.schemas import EvidenceItem

def run_graph_rag_pipeline(text: str):
    kg = get_kg()
    llm = get_llm("groq")
    
    # 1. Symptom Extraction (Agentic Step 1)
    # Extracts "burning stomach" -> "Heartburn/GERD" based on clinical terms
    formal_entities = extract_and_normalize_entities(text)
    
    # 2. Pure Graph Retrieval (Agentic Step 2)
    # Traverses medical_kg.csv for connections
    candidates = kg.get_raw_candidates(formal_entities)
    
    # 3. Clinical Reasoning based ONLY on Graph Evidence
    unique_diseases = list(set([c['disease'] for c in candidates]))
    
    system_msg = (
        "You are an expert Clinical Diagnostician. I will provide a patient transcript "
        "and a set of clinical facts retrieved from a Knowledge Graph.\n\n"
        "YOUR TASK: Predict the top 5 most likely diagnoses based ONLY on the graph evidence.\n"
        "DO NOT use external web search. If the graph is empty, explain what symptoms "
        "could not be matched and suggest further clinical investigation."
    )
    
    evidence_str = "\n".join(
        f"- {c['disease']} has relationship '{c['relation']}' with symptom '{c['symptom']}' (Source: {c.get('source', 'KG')})"
        for c in candidates[:30]
    )
    
    user_msg = (
        f"PATIENT TRANSCRIPT: {text}\n\n"
        f"EXTRACTED CLINICAL TERMS: {', '.join(formal_entities)}\n\n"
        f"GRAPH EVIDENCE:\n{evidence_str}"
    )
    
    try:
        ranking_response = llm.invoke([
            ("system", system_msg),
            ("human", user_msg)
        ])
        full_context = ranking_response.content
    except Exception as e:
        full_context = f"Graph matches found for: {', '.join(formal_entities)}"

    # 4. Generate Structured Report
    report = generate_medical_report(text, "graph_rag", context=full_context)
    report.thought_process = f"### 📊 Pure Knowledge Graph Traversal\n**Clinical Entities:** {', '.join(formal_entities)}\n\n{full_context}"
    
    # Map graph candidates to EvidenceItems for UI
    report.evidence_items = [
        EvidenceItem(
            source=str(c.get("source", "KG")),
            snippet=f"{c['disease']} -> {c['relation']} -> {c['symptom']}",
            metadata={k: v for k, v in c.items() if k != "disease" and k != "symptom"},
        )
        for c in candidates[:10]
    ]
    
    return report
