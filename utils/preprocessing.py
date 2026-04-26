"""Shared text preprocessing helpers."""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List


WHITESPACE_RE = re.compile(r"\s+")
FILLER_RE = re.compile(r"\b(uh+|um+|erm+|ah+|like|you know)\b", flags=re.IGNORECASE)
SPEAKER_RE = re.compile(r"\b(?:doctor|dr|patient|nurse|caregiver)\s*[:\-]", flags=re.IGNORECASE)


def clean_text(text: str) -> str:
    text = (text or "").strip()
    text = text.replace("\ufeff", " ")
    text = WHITESPACE_RE.sub(" ", text)
    return text.strip()


def normalize_transcript(text: str) -> str:
    text = clean_text(text)
    text = SPEAKER_RE.sub("", text)
    text = FILLER_RE.sub("", text)
    text = text.replace("..", ".")
    return clean_text(text)


def infer_language_hint(text: str) -> str:
    lowered = (text or "").lower()
    hindi_markers = ["hai", "nahi", "dard", "bukhar", "pet", "saans"]
    marathi_markers = ["ahe", "nahi", "dukhat", "tapas", "pota"]
    bengali_markers = ["ache", "nei", "betha", "jhor", "pet"]
    if any(marker in lowered for marker in hindi_markers):
        return "hi"
    if any(marker in lowered for marker in marathi_markers):
        return "mr"
    if any(marker in lowered for marker in bengali_markers):
        return "bn"
    return "en"


def translate_if_needed(text: str, target_language: str = "en") -> str:
    # Phase 1 keeps translation as a hook only; we preserve the original content.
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
