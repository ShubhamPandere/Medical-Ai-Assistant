"""Audio transcription helper."""

from __future__ import annotations

import tempfile
import os
from pathlib import Path
from typing import Any

try:
    from groq import Groq
except ModuleNotFoundError:
    Groq = None  # type: ignore[assignment]

from core.config import CONFIG

# --- Local Model Support (AI4Bharat IndicConformer 600M) ---
_INDIC_MODEL = None
MODEL_PATH = os.getenv(
    "INDIC_MODEL_PATH",
    str((Path(__file__).resolve().parents[1] / "Data" / "models" / "indic_conformer_model").resolve()),
)

def _get_local_indic_model():
    global _INDIC_MODEL
    if _INDIC_MODEL is None:
        import sys
        import torch
        from huggingface_hub import snapshot_download
        
        # Ensure model is fully downloaded (check for the loader script)
        if not os.path.exists(os.path.join(MODEL_PATH, "model_onnx.py")):
            hf_token = CONFIG.hf_token
            if not hf_token:
                # We return a string instead of None so we can show it in the UI
                return "ERROR: Missing HF_TOKEN in .env file. Please add your Hugging Face token to use local models."
                
            print(f"Downloading AI4Bharat 600M model to {MODEL_PATH}...")
            try:
                snapshot_download(
                    repo_id="ai4bharat/indic-conformer-600m-multilingual",
                    local_dir=MODEL_PATH,
                    resume_download=True,
                    token=hf_token
                )
            except Exception as e:
                return f"ERROR downloading model: {e}"
            
        if MODEL_PATH not in sys.path:
            sys.path.append(MODEL_PATH)
            
        try:
            from model_onnx import IndicASRModel, IndicASRConfig
            device = "cuda" if torch.cuda.is_available() else "cpu"
            config = IndicASRConfig(ts_folder=MODEL_PATH)
            _INDIC_MODEL = IndicASRModel(config).to(device)
            _INDIC_MODEL.eval()
        except Exception as e:
            return f"ERROR loading model architecture: {e}"
            
    return _INDIC_MODEL


def _make_groq_client():
    if Groq is None or not CONFIG.groq_api_key:
        return None
    return Groq(api_key=CONFIG.groq_api_key)


def _get_file_bytes(audio_file: Any) -> tuple[str, bytes]:
    """Returns (filename, raw_bytes) from a Streamlit UploadedFile or similar."""
    if hasattr(audio_file, "seek"):
        audio_file.seek(0)
    name = getattr(audio_file, "name", "audio.mp3")
    if hasattr(audio_file, "getvalue"):
        return name, audio_file.getvalue()
    return name, audio_file.read()


def _filter_hallucinations(raw_text: str) -> str:
    hallucinations = [
        "Transcription by CastingWords", "Transcription by", "CastingWords",
        "Thanks for watching", "Thank you for watching", "Please subscribe",
        "Thank you.", "Thank you"
    ]
    filtered_text = raw_text
    for h in hallucinations:
        filtered_text = filtered_text.replace(h, "").strip()
    return filtered_text if len(filtered_text) > 3 else ""


# ─────────────────────────────────────────────
# SARVAM — uses official sarvamai SDK
# ─────────────────────────────────────────────

LANG_MAP = {"hi": "hi-IN", "bn": "bn-IN", "mr": "mr-IN", "en": "en-IN"}


def _sarvam_transcribe(audio_file: Any, mode: str = "transcribe", language_code: str | None = None) -> str:
    """
    Transcribes/translates audio using the official Sarvam AI SDK (Saaras v3 Batch API).
    Handles audio of any length.
    """
    if not CONFIG.sarvam_api_key:
        return "[Sarvam API key missing. Please add SARVAM_API_KEY to .env]"

    try:
        from sarvamai import SarvamAI
    except ImportError:
        return "[sarvamai package not installed. Run: pip install sarvamai]"

    name, content = _get_file_bytes(audio_file)
    filename = Path(name).name
    mapped_lang = LANG_MAP.get(language_code, "unknown") if language_code else "unknown"

    # Write audio to a temp file — the SDK requires a file path
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(filename).suffix) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        client = SarvamAI(api_subscription_key=CONFIG.sarvam_api_key)

        # Create the batch job with diarization enabled
        job = client.speech_to_text_job.create_job(
            model="saaras:v3",
            mode=mode,
            language_code=mapped_lang,
            with_diarization=True, # --- Enabled Diarization ---
        )

        # Upload, start, and wait for completion
        job.upload_files(file_paths=[tmp_path])
        job.start()
        job.wait_until_complete()

        # Collect results
        file_results = job.get_file_results()
        failed = file_results.get("failed", [])
        if failed:
            err = failed[0].get("error_message", "Unknown error")
            return f"[Sarvam Job Failed: {err}]"

        # Download outputs to a temp dir
        with tempfile.TemporaryDirectory() as out_dir:
            job.download_outputs(output_dir=out_dir)

            # Find the downloaded JSON file
            out_files = list(Path(out_dir).glob("*.json"))
            if not out_files:
                return "[Sarvam: Job completed but no output file was downloaded]"

            import json
            with open(out_files[0], "r", encoding="utf-8") as f:
                result = json.load(f)

            # --- Process Diarized Transcript ---
            diarized = result.get("diarized_transcript")
            if isinstance(diarized, dict):
                entries = diarized.get("entries", [])
                formatted_parts = []
                for entry in entries:
                    speaker = entry.get("speaker_id", "Unknown")
                    text = entry.get("transcript", "").strip()
                    if text:
                        # Clean up speaker label for better display
                        speaker_label = f"Speaker {speaker}" if str(speaker).isdigit() else speaker
                        formatted_parts.append(f"**{speaker_label}:** {text}")
                
                if formatted_parts:
                    return "\n\n".join(formatted_parts)

            # Fallback to plain transcript if diarization failed or is empty
            transcript = result.get("transcript", "")
            return transcript.strip() if transcript else "[Sarvam: No transcript found]"

            return f"[Sarvam: Transcript empty in output file. Raw: {result}]"

    except Exception as e:
        return f"[Sarvam Exception: {e}]"
    finally:
        os.unlink(tmp_path)


# ─────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────

def transcribe_audio(audio_file: Any, language_code: str | None = None, provider: str = "Groq") -> str:
    if not audio_file:
        return ""

    if provider == "Sarvam":
        return _sarvam_transcribe(audio_file, mode="transcribe", language_code=language_code)

    if provider == "Local":
        model = _get_local_indic_model()
        if isinstance(model, str):
            return model # This is the error message from _get_local_indic_model
        if not model:
            return f"[Local IndicConformer (600M) not found at {MODEL_PATH}]"
        
        name, content = _get_file_bytes(audio_file)
        filename = Path(name).name
        
        # 1. Save original to temp
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(filename).suffix) as tmp_in:
            tmp_in.write(content)
            tmp_in_path = tmp_in.name
        
        # 2. Convert to 16kHz Mono WAV (most compatible for ASR)
        tmp_wav_path = tmp_in_path + ".wav"
        try:
            import subprocess
            import torch
            import torchaudio
            
            # Force 16k sample rate and mono channel
            cmd = [
                "ffmpeg", "-y", "-i", tmp_in_path, 
                "-ar", "16000", "-ac", "1", tmp_wav_path
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            
            # Load as tensor [1, T]
            wav, sr = torchaudio.load(tmp_wav_path)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            wav = wav.to(device)
            
            lang = language_code if language_code else "bn"
            # Notebook uses model(wav, lang_code, decoding)
            # Default decoding to 'ctc' for speed, or 'rnnt' for accuracy
            with torch.no_grad():
                transcript = model(wav, lang, "rnnt")
            
            return str(transcript).strip() if transcript else "[Local transcription returned empty result]"
        except Exception as e:
            return f"[Local Transcription Error: {e}]"
        finally:
            for p in [tmp_in_path, tmp_wav_path]:
                if os.path.exists(p):
                    os.unlink(p)

    # --- Groq / Whisper ---
    client = _make_groq_client()
    if not client:
        return "[Groq client unavailable — check GROQ_API_KEY]"

    try:
        if hasattr(audio_file, "seek"):
            audio_file.seek(0)
        name = getattr(audio_file, "name", "audio.mp3")

        prompt_map = {
            "en": "Doctor, Patient, medical consultation, diagnosis, symptoms, treatment.",
            "hi": "डॉक्टर, मरीज, चिकित्सा, दर्द, पेट, बुखार, समस्या।",
            "bn": "ডাক্তার, রোগী, চিকিৎসা, ব্যথা, পেট, জ্বর, সমস্যা।"
        }

        if hasattr(audio_file, "getvalue"):
            file_tuple = (name, audio_file.getvalue())
        else:
            file_tuple = audio_file

        kwargs: dict[str, Any] = {
            "file": file_tuple,
            "model": "whisper-large-v3",
            "response_format": "text",
        }
        if language_code:
            kwargs["language"] = language_code
            kwargs["prompt"] = prompt_map.get(language_code, prompt_map["en"])

        res = client.audio.transcriptions.create(**kwargs)
        raw = res if isinstance(res, str) else getattr(res, "text", str(res))
        return _filter_hallucinations(raw)
    except Exception as e:
        return f"[Groq transcription error: {e}]"


def translate_audio(audio_file: Any, provider: str = "Groq") -> str:
    if not audio_file:
        return ""

    if provider == "Sarvam":
        return _sarvam_transcribe(audio_file, mode="translate")

    # --- Groq / Whisper ---
    client = _make_groq_client()
    if not client:
        return ""

    try:
        if hasattr(audio_file, "seek"):
            audio_file.seek(0)
        name = getattr(audio_file, "name", "audio.mp3")

        if hasattr(audio_file, "getvalue"):
            file_tuple = (name, audio_file.getvalue())
        else:
            file_tuple = audio_file

        res = client.audio.translations.create(
            file=file_tuple,
            model="whisper-large-v3",
            response_format="text",
        )
        raw = res if isinstance(res, str) else getattr(res, "text", str(res))
        return _filter_hallucinations(raw)
    except Exception as e:
        return f"[Groq translation error: {e}]"
