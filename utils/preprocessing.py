"""Shared text preprocessing helpers."""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List


WHITESPACE_RE = re.compile(r"[ \t]+")
LINE_BREAK_RE = re.compile(r"\n\s*\n")
FILLER_RE = re.compile(r"\b(uh+|um+|erm+|ah+|like|you know)\b", flags=re.IGNORECASE)
SPEAKER_RE = re.compile(r"\b(?:doctor|dr|patient|nurse|caregiver)(?!\d)\s*[:\-]", flags=re.IGNORECASE)


def clean_text(text: str) -> str:
    text = (text or "").strip()
    text = text.replace("\ufeff", " ")
    # Squash horizontal spaces/tabs but PRESERVE newlines
    text = WHITESPACE_RE.sub(" ", text)
    # Normalize excessive newlines but keep at least double newlines for Markdown
    text = re.sub(r"([^\n])\n([^\n])", r"\1\n\n\2", text) # Convert single to double
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_transcript(text: str) -> str:
    text = clean_text(text)
    text = SPEAKER_RE.sub("", text)
    text = FILLER_RE.sub("", text)
    text = text.replace("..", ".")
    return clean_text(text)


def infer_language_hint(text: str) -> str:
    if not text:
        return "en"
    # Check for script-based detection
    if re.search(r"[\u0980-\u09FF]", text): # Bengali script
        return "bn"
    if re.search(r"[\u0900-\u097F]", text): # Devanagari script (Hindi/Marathi)
        return "hi"
        
    lowered = text.lower()
    hindi_markers = ["hai", "nahi", "dard", "bukhar", "pet", "saans", "kya", "toh", "kaise"]
    marathi_markers = ["ahe", "nahi", "dukhat", "tapas", "pota", "kay", "havay"]
    bengali_markers = ["ache", "nei", "betha", "jhor", "pet", "ki", "tahole", "hochche"]
    if any(marker in lowered for marker in hindi_markers):
        return "hi"
    if any(marker in lowered for marker in marathi_markers):
        return "mr"
    if any(marker in lowered for marker in bengali_markers):
        return "bn"
    return "en"


def translate_if_needed(text: str, target_language: str = "en") -> str:
    from core.config import CONFIG
    try:
        from groq import Groq
    except ModuleNotFoundError:
        return clean_text(text)
    
    lang = infer_language_hint(text)
    if lang == "en" or not CONFIG.groq_api_key:
        return clean_text(text)
    
    try:
        client = Groq(api_key=CONFIG.groq_api_key)
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": (
                    f"You are a professional medical interpreter. Translate the following medical transcript into {target_language}.\n\n"
                    "CRITICAL CONSTRAINTS:\n"
                    "1. Provide a direct, line-by-line translation.\n"
                    "2. PRESERVE all speaker labels (e.g., 'Speaker 0:', 'Speaker 1:') exactly.\n"
                    "3. DO NOT include any preamble, explanations, or multiple versions (e.g., do NOT use words like 'becomes', 'translated to', or 'improved version').\n"
                    "4. Maintain all clinical terms and symptoms accurately.\n"
                    "5. Keep the exact dialogue structure with line breaks between speakers.\n\n"
                    "Output ONLY the final translated text."
                )},
                {"role": "user", "content": text}
            ],
            model="llama-3.3-70b-versatile",
            temperature=0,
        )
        translated = response.choices[0].message.content.strip()
        # Ensure we don't return an empty string if translation failed
        return clean_text(translated) if translated else clean_text(text)
    except Exception as e:
        print(f"Translation error: {e}")
        return clean_text(text)


def split_sentences(text: str) -> List[str]:
    text = clean_text(text)
    if not text:
        return []
    return [segment.strip() for segment in re.split(r"(?<=[.!?])\s+", text) if segment.strip()]


def extract_keywords(text: str, max_keywords: int = 12) -> List[str]:
    # Clean and tokenize
    text = text.lower()
    tokens = re.findall(r"\b[a-z]{3,}\b", text)
    
    stopwords = {
        "the", "and", "with", "from", "have", "has", "had", "for", "that",
        "this", "there", "were", "was", "you", "your", "are", "but", "not",
        "into", "then", "been", "also", "patient", "doctor", "please", "past",
        "months", "year", "since", "happening", "place", "something", "anytime"
    }
    
    # 1. Extract unigrams
    unigrams = [t for t in tokens if t not in stopwords]
    
    # 2. Extract bigrams (e.g., "stomach ache", "burning sensation")
    bigrams = []
    for i in range(len(tokens) - 1):
        if tokens[i] not in stopwords and tokens[i+1] not in stopwords:
            bigrams.append(f"{tokens[i]} {tokens[i+1]}")
            
    # Combine and prioritize bigrams
    all_keywords = bigrams + unigrams
    unique_keywords: List[str] = []
    for kw in all_keywords:
        if kw not in unique_keywords:
            unique_keywords.append(kw)
        if len(unique_keywords) >= max_keywords:
            break
            
    return unique_keywords


def keyword_counts(text: str) -> Dict[str, int]:
    tokens = extract_keywords(text, max_keywords=200)
    return dict(Counter(tokens))
