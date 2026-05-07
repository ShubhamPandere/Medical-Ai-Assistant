from __future__ import annotations

from utils.preprocessing import normalize_transcript, translate_if_needed
from core.schemas import PipelineResult
from pipelines.few_shot_pipeline import run_few_shot_pipeline
from pipelines.cot_pipeline import run_cot_pipeline
from pipelines.rag_pipeline import run_rag_pipeline
from pipelines.agentic_rag_pipeline import run_agentic_rag_pipeline
from pipelines.graph_rag_pipeline import run_graph_rag_pipeline


ROUTE_ALIASES = {
    "fewshot": "few_shot",
    "few-shot": "few_shot",
    "few_shot": "few_shot",
    "cot": "cot",
    "chain": "cot",
    "chain_of_thought": "cot",
    "rag": "rag",
    "agentic": "agentic_rag",
    "agentic_rag": "agentic_rag",
    "graph": "graph_rag",
    "graph_rag": "graph_rag",
    "kg": "graph_rag",
    "auto": "auto",
}


def normalize_route(route: str | None) -> str:
    if not route:
        return "auto"
    return ROUTE_ALIASES.get(route.strip().lower(), route.strip().lower())


def select_route(text: str) -> str:
    lowered = text.lower()
    symptom_terms = ["pain", "fever", "cough", "headache", "nausea", "rash", "breathing", "stomach", "vomit"]
    graph_terms = ["drug interaction", "contraindication", "allergy to", "side effect", "interaction between"]
    live_terms = ["new drug", "latest guideline", "recent outbreak", "rare disease", "rare condition", "updated recommendation"]
    reasoning_terms = ["why", "reason", "explain", "differential", "thinking"]

    if any(k in lowered for k in graph_terms):
        return "graph_rag"
    if any(k in lowered for k in live_terms):
        return "agentic_rag"
    if any(k in lowered for k in reasoning_terms):
        return "cot"
    if any(k in lowered for k in ["lookup", "evidence", "reference", "source"]):
        return "rag"
    if sum(1 for term in symptom_terms if term in lowered) >= 2:
        return "graph_rag"
    return "few_shot"


def run_analysis(raw_text: str, route: str | None = None, translated_text: str | None = None) -> PipelineResult:
    if translated_text:
        cleaned = translate_if_needed(normalize_transcript(translated_text))
    else:
        cleaned = translate_if_needed(normalize_transcript(raw_text))
        
    selected_route = normalize_route(route)
    if selected_route == "auto":
        selected_route = select_route(cleaned)

    if selected_route == "cot":
        report = run_cot_pipeline(cleaned)
    elif selected_route == "rag":
        report = run_rag_pipeline(cleaned)
    elif selected_route == "agentic_rag":
        report = run_agentic_rag_pipeline(cleaned)
    elif selected_route == "graph_rag":
        report = run_graph_rag_pipeline(cleaned)
    else:
        report = run_few_shot_pipeline(cleaned)

    return PipelineResult(
        report=report, 
        cleaned_text=cleaned, 
        raw_text=raw_text, 
        route=selected_route
    )
