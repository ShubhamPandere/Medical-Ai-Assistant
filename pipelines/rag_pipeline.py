"""RAG pipeline extracted from the notebook export.

This module keeps the runtime import-safe while still supporting the real
Pinecone / Hugging Face / LangChain stack when those packages and credentials
are available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, List, Sequence

from utils.preprocessing import clean_text, extract_keywords, normalize_transcript, translate_if_needed
from core.schemas import EvidenceItem, MedicalReport

try:  # optional runtime dependencies
    from langchain_community.embeddings import HuggingFaceEmbeddings
except ModuleNotFoundError:  # pragma: no cover
    HuggingFaceEmbeddings = None  # type: ignore[assignment]

try:
    from langchain_pinecone import PineconeVectorStore
except ModuleNotFoundError:  # pragma: no cover
    PineconeVectorStore = None  # type: ignore[assignment]

try:
    from langchain_core.documents import Document
except ModuleNotFoundError:  # pragma: no cover
    @dataclass
    class Document:  # type: ignore[override]
        page_content: str
        metadata: dict[str, Any] | None = None


DEFAULT_INDEX_NAME = "medical-rag"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_TOP_K = 3

_vectorstore: Any | None = None
_retriever: Any | None = None


def get_embeddings():
    if HuggingFaceEmbeddings is None:
        return None
    return HuggingFaceEmbeddings(model_name=DEFAULT_EMBEDDING_MODEL)


def get_vectorstore():
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore

    embeddings = get_embeddings()
    if embeddings is None or PineconeVectorStore is None:
        return None

    try:
        from core.config import CONFIG
        _vectorstore = PineconeVectorStore(
            index_name=CONFIG.pinecone_index_name,
            embedding=embeddings,
            text_key="page_content",
        )
    except Exception:
        _vectorstore = None
    return _vectorstore


def get_retriever():
    global _retriever
    if _retriever is not None:
        return _retriever

    vectorstore = get_vectorstore()
    if vectorstore is None:
        return None

    try:
        _retriever = vectorstore.as_retriever(search_kwargs={"k": DEFAULT_TOP_K})
    except Exception:
        _retriever = None
    return _retriever


def _make_fallback_docs(query: str) -> list[Document]:
    return [
        Document(
            page_content=f"No indexed evidence found for: {query}",
            metadata={"source": "fallback", "query": query},
        )
    ]


def retrieve_context(query: str) -> list[Document]:
    query = translate_if_needed(normalize_transcript(query))
    docs: list[Document] = []

    retriever = get_retriever()
    if retriever is not None:
        try:
            docs = list(retriever.invoke(query))
        except Exception:
            docs = []

    if not docs:
        docs = _make_fallback_docs(query)
    return docs


def format_context(docs: Sequence[Document]) -> str:
    parts: list[str] = []
    for idx, doc in enumerate(docs, start=1):
        metadata = getattr(doc, "metadata", None) or {}
        source = metadata.get("source") or metadata.get("file_name") or metadata.get("title") or "unknown"
        snippet = clean_text(getattr(doc, "page_content", ""))
        if len(snippet) > 900:
            snippet = snippet[:900].rstrip() + "..."
        parts.append(f"[{idx}] Source: {source}\n{snippet}")
    return "\n\n".join(parts)


def clean_transcript(raw_text: str) -> str:
    return normalize_transcript(raw_text)


def build_evidence_items(docs: Iterable[Document]) -> list[EvidenceItem]:
    items: list[EvidenceItem] = []
    for doc in docs:
        metadata = getattr(doc, "metadata", None) or {}
        items.append(
            EvidenceItem(
                source=str(metadata.get("source") or metadata.get("file_name") or "retriever"),
                snippet=clean_text(getattr(doc, "page_content", ""))[:300],
                metadata=dict(metadata),
            )
        )
    return items


from core._pipeline_common import build_report, priority_keywords, scenario_from_text, generate_medical_report


def build_medical_report(transcript: str, context_docs: Sequence[Document]) -> MedicalReport:
    context_text = format_context(context_docs)
    
    report = generate_medical_report(transcript, "rag", context=context_text)
    
    # Enrich the report with evidence items from the retriever
    report.evidence_items = build_evidence_items(context_docs)
    
    return report


def run_rag_pipeline(text: str) -> MedicalReport:
    docs = retrieve_context(text)
    return build_medical_report(text, docs)


def rag_chain(text: str) -> MedicalReport:
    return run_rag_pipeline(text)


def run_analysis_pipeline(raw_text: str, method: str = "RAG Based"):
    method = (method or "").lower()
    cleaned_text = clean_transcript(raw_text)

    if "chain" in method:
        from cot_pipeline import run_cot_pipeline

        report = run_cot_pipeline(cleaned_text)
    elif "few" in method:
        from few_shot_pipeline import run_few_shot_pipeline

        report = run_few_shot_pipeline(cleaned_text)
    else:
        report = run_rag_pipeline(cleaned_text)

    return report, cleaned_text
