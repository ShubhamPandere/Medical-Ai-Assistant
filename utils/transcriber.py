"""Audio transcription helper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    from groq import Groq
except ModuleNotFoundError:  # pragma: no cover - optional dependency
    Groq = None  # type: ignore[assignment]

from core.config import CONFIG


def _make_client():
    if Groq is None or not CONFIG.groq_api_key:
        return None
    return Groq(api_key=CONFIG.groq_api_key)


def transcribe_audio(audio_file: Any, language_code: str | None = None) -> str:
    if audio_file is None:
        return ""

    client = _make_client()
    if client is None:
        name = getattr(audio_file, "name", None)
        if name:
            return f"[transcription unavailable in offline mode for {Path(name).name}]"
        return "[transcription unavailable in offline mode]"

    try:
        if hasattr(audio_file, "seek"):
            audio_file.seek(0)
        transcript = client.audio.transcriptions.create(
            file=audio_file,
            model="whisper-large-v3",
            language=language_code,
            response_format="text",
        )
        return transcript if isinstance(transcript, str) else getattr(transcript, "text", str(transcript))
    except Exception as exc:  # pragma: no cover - network / service dependent
        name = getattr(audio_file, "name", "audio")
        return f"[transcription failed for {name}: {exc}]"

