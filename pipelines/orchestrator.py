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
    if any(k in lowered for k in ["primekg", "graph", "drug interaction", "contraindication"]):
        return "graph_rag"
    if any(k in lowered for k in ["uncertain", "multi-hop", "multiple conditions", "complex", "severe"]):
        return "agentic_rag"
    if any(k in lowered for k in ["why", "reason", "explain", "differential", "thinking"]):
        return "cot"
    if any(k in lowered for k in ["lookup", "evidence", "guideline", "reference", "source"]):
        return "rag"
    return "few_shot"


def run_analysis(raw_text: str, route: str | None = None) -> PipelineResult:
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

