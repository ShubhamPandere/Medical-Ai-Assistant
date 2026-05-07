"""Shared configuration for the medical assistant pipelines."""

from __future__ import annotations

import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:  
    def load_dotenv() -> None: 
        return None


load_dotenv()


@dataclass(frozen=True)
class AppConfig:
    groq_api_key: str | None = os.getenv("GROQ_API_KEY")
    pinecone_api_key: str | None = os.getenv("PINECONE_API_KEY")
    tavily_api_key: str | None = os.getenv("TAVILY_API_KEY")
    google_api_key: str | None = os.getenv("GOOGLE_API_KEY")
    open_router_api_key: str | None = os.getenv("OPEN_ROUTER_API_KEY")
    icd_client_id: str | None = os.getenv("ICD_CLIENT_ID")
    icd_client_secret: str | None = os.getenv("ICD_CLIENT_SECRET")
    sarvam_api_key: str | None = os.getenv("SARVAM_API_KEY")
    hf_token: str | None = os.getenv("HF_TOKEN")

    primary_reasoning_model: str = os.getenv("PRIMARY_MODEL", "llama-3.3-70b-versatile")
    secondary_reasoning_model: str = os.getenv("SECONDARY_MODEL", "gemini-3-flash-preview")
    frontier_reasoning_model: str = os.getenv("FRONTIER_MODEL", "llama-3.3-70b-versatile")
    extraction_model: str = os.getenv("EXTRACTION_MODEL", "llama-3.3-70b-versatile")
    fallback_model: str = os.getenv("FALLBACK_MODEL", "llama-3.3-70b-versatile")
    transcription_model: str = os.getenv("WHISPER_MODEL", "whisper-large-v3")

    default_model_name: str = os.getenv("DEFAULT_MODEL_NAME", "google/gemma-4-31b-it:free")
    default_temperature: float = float(os.getenv("DEFAULT_TEMPERATURE", "0.0"))
    default_top_p: float = float(os.getenv("DEFAULT_TOP_P", "1.0"))
    default_max_tokens: int = int(os.getenv("DEFAULT_MAX_TOKENS", "1200"))
    default_seed: int | None = int(os.getenv("DEFAULT_SEED", "7")) if os.getenv("DEFAULT_SEED") else 7
    default_reasoning_effort: str = os.getenv("DEFAULT_REASONING_EFFORT", "low")
    include_reasoning_trace: bool = os.getenv("INCLUDE_REASONING_TRACE", "0").strip().lower() in {"1", "true", "yes", "on"}
    pinecone_index_name: str = os.getenv("PINECONE_INDEX_NAME", "medical-rag")
    top_k: int = int(os.getenv("TOP_K", "5"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "600"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "80"))

    medical_red_flags = (
        "chest pain",
        "shortness of breath",
        "difficulty breathing",
        "severe bleeding",
        "loss of consciousness",
        "stroke",
        "suicidal",
        "seizure",
    )


CONFIG = AppConfig()
