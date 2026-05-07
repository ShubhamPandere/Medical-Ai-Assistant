from core._pipeline_common import generate_medical_report, get_llm
from core.config import CONFIG
from core.schemas import EvidenceItem
from utils.entity_extractor import extract_and_normalize_entities
from utils.kg_utils import get_kg


def run_graph_rag_pipeline(text: str):
    kg = get_kg()
    llm = get_llm("groq")

    # 1. Deterministic-first symptom normalization
    formal_entities = extract_and_normalize_entities(text)

    # 2. Pure graph retrieval over the medical KG
    candidates = kg.get_raw_candidates(formal_entities)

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
        if llm is None:
            raise ValueError("LLM unavailable")
        ranking_response = llm.invoke([
            ("system", system_msg),
            ("human", user_msg)
        ])
        full_context = ranking_response.content
    except Exception:
        full_context = f"Graph matches found for: {', '.join(formal_entities)}"

    report = generate_medical_report(text, "graph_rag", context=full_context)
    if CONFIG.include_reasoning_trace:
        report.thought_process = (
            "### Pure Knowledge Graph Traversal\n"
            f"Clinical Entities: {', '.join(formal_entities)}\n\n{full_context}"
        )

    report.evidence_items = [
        EvidenceItem(
            source=str(c.get("source", "KG")),
            snippet=f"{c['disease']} -> {c['relation']} -> {c['symptom']}",
            metadata={k: v for k, v in c.items() if k not in {"disease", "symptom"}},
        )
        for c in candidates[:10]
    ]

    return report
