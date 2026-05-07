from __future__ import annotations

from typing import Any, List, Optional
from pydantic import BaseModel, Field

class EvidenceItem(BaseModel):
    source: str = Field(default="unknown")
    snippet: str = Field(default="")
    url: Optional[str] = Field(default=None)
    metadata: dict = Field(default_factory=dict)

class MedicalReport(BaseModel):
    clinical_summary: str = Field(default="Analysis in progress...")
    possible_diagnoses: List[str] = Field(default_factory=list)
    confidence_scores: List[float] = Field(default_factory=list)
    medication_suggestions: List[str] = Field(default_factory=list)
    follow_up_questions: List[str] = Field(default_factory=list)
    red_flags: List[str] = Field(
        default_factory=list,
        description=(
            "CRITICAL: List ONLY red flag symptoms that are EXPLICITLY and DIRECTLY stated word-for-word "
            "in the transcript. Do NOT infer, extrapolate, or add any symptom that is not clearly "
            "mentioned by the patient or doctor. For example, if the patient says 'I vomit', do NOT "
            "list 'vomiting blood' — only list 'vomiting'. If no explicit red flag symptoms (e.g. "
            "chest pain, loss of consciousness, severe bleeding, seizure, stroke, suicidal ideation, "
            "difficulty breathing) are directly mentioned, return an empty list."
        )
    )
    evidence_used: List[str] = Field(default_factory=list)
    evidence_items: List[EvidenceItem] = Field(default_factory=list)
    thought_process: Optional[str] = Field(default=None)
    pipeline_name: str = Field(default="unknown")

class PipelineResult(BaseModel):
    report: MedicalReport
    route: str = Field(default="unknown")
    cleaned_text: str = Field(default="")
    raw_text: str = Field(default="")
