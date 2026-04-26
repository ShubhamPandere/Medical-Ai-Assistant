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

    # Frontier Reasoning Models
    primary_reasoning_model: str = os.getenv("PRIMARY_MODEL", "llama-3.3-70b-versatile")
    secondary_reasoning_model: str = os.getenv("SECONDARY_MODEL", "gemini-3-flash-preview")
    frontier_reasoning_model: str = os.getenv("FRONTIER_MODEL", "nvidia/nemotron-3-super-120b-a12b:free")
    transcription_model: str = os.getenv("WHISPER_MODEL", "whisper-large-v3")

    default_model_name: str = os.getenv("DEFAULT_MODEL_NAME", "llama-3.3-70b-versatile")
    default_temperature: float = float(os.getenv("DEFAULT_TEMPERATURE", "0.1"))
    pinecone_index_name: str = os.getenv("PINECONE_INDEX_NAME", "medical-rag")
    top_k: int = int(os.getenv("TOP_K", "3"))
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
