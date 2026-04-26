from __future__ import annotations

import html
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import networkx as nx

from core.config import CONFIG
from utils.icd11_client import ICD11Client


SYMPTOM_HINTS = [
    "symptom", "symptoms", "signs", "indicate", "include", "includes", "cause", "causes",
    "treated", "treatment", "therapy", "diagnosis", "diagnosed", "risk factor", "complication",
    "complications", "red flag", "emergency"
]

STOP_TERMS = {
    "patient", "doctor", "children", "adult", "adults", "people", "condition", "disease",
    "disorder", "syndrome", "illness", "test", "tests", "therapy", "treatment", "diagnosis",
    "symptom", "symptoms", "sign", "signs", "may", "might", "also", "can", "include", "includes",
}


def _local_path(path: str | Path) -> Path:
    return Path(path).resolve()


def _strip_html(text: str) -> str:
    if not text:
        return ""
    text = html.unescape(text)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"</p\s*>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _split_terms(text: str) -> list[str]:
    if not text:
        return []
    pieces = re.split(r",|;|/|\band\b|\bor\b", text, flags=re.I)
    out: list[str] = []
    for piece in pieces:
        piece = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9'()\- ]+$", "", piece).strip()
        if len(piece) < 3:
            continue
        if piece.lower() in STOP_TERMS:
            continue
        if len(piece.split()) > 8:
            continue
        out.append(piece)
    return out


def _section_sentences(summary: str) -> list[str]:
    cleaned = _strip_html(summary)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]


def _extract_relevant_terms(summary: str, section_keywords: list[str]) -> list[str]:
    sentences = _section_sentences(summary)
    terms: list[str] = []
    for sentence in sentences:
        lowered = sentence.lower()
        if any(key in lowered for key in section_keywords):
            terms.extend(_split_terms(sentence))
    # Deduplicate while preserving order
    seen = set()
    result = []
    for term in terms:
        norm = term.lower()
        if norm not in seen:
            seen.add(norm)
            result.append(term)
    return result


@dataclass
class MedlineTopic:
    title: str
    url: str
    summary: str
    aliases: list[str]
    groups: list[str]
    sites: list[dict[str, str]]
    source_id: str
    source_language: str


class MedlinePlusKGBuilder:
    def __init__(self, xml_path: str | Path, gale_csv_path: str | Path | None = None):
        self.xml_path = _local_path(xml_path)
        self.gale_csv_path = _local_path(gale_csv_path) if gale_csv_path else None
        self.icd = ICD11Client()
        self.graph = nx.MultiDiGraph()
        self.rows: list[dict[str, Any]] = []

    def _parse_topics(self) -> list[MedlineTopic]:
        print(f"Parsing MedlinePlus XML: {self.xml_path}...")
        tree = ET.parse(self.xml_path)
        root = tree.getroot()
        topics: list[MedlineTopic] = []
        for topic in root.findall("health-topic"):
            title = (topic.attrib.get("title") or "").strip()
            if not title:
                continue
            summary = topic.findtext("full-summary", default="") or ""
            aliases = [el.text.strip() for el in topic.findall("also-called") if el.text and el.text.strip()]
            aliases.extend([el.text.strip() for el in topic.findall("see-reference") if el.text and el.text.strip()])
            groups = [el.text.strip() for el in topic.findall("group") if el.text and el.text.strip()]
            sites = []
            for site in topic.findall("site"):
                sites.append(
                    {
                        "title": (site.attrib.get("title") or "").strip(),
                        "url": (site.attrib.get("url") or "").strip(),
                        "organization": (site.findtext("organization", default="") or "").strip(),
                        "category": (site.findtext("information-category", default="") or "").strip(),
                    }
                )
            topics.append(
                MedlineTopic(
                    title=title,
                    url=(topic.attrib.get("url") or "").strip(),
                    summary=summary,
                    aliases=list(dict.fromkeys([a for a in aliases if a])),
                    groups=list(dict.fromkeys([g for g in groups if g])),
                    sites=sites,
                    source_id=topic.attrib.get("id", ""),
                    source_language=topic.attrib.get("language", ""),
                )
            )
        print(f"Found {len(topics)} topics.")
        return topics

    def _add_node(self, name: str, **attrs: Any) -> None:
        name = name.strip()
        if not name:
            return
        self.graph.add_node(name, **attrs)

    def _add_edge(self, x: str, y: str, relation: str, **attrs: Any) -> None:
        if not x or not y:
            return
        self.graph.add_edge(x, y, relation=relation, **attrs)
        row = {"x_name": x, "relation": relation, "y_name": y, "display_relation": relation.replace("_", " ")}
        row.update(attrs)
        self.rows.append(row)

    def _link_medical_terms(self, topic: MedlineTopic, canonical: dict[str, Any]) -> None:
        disease = canonical.get("preferred_label") or topic.title
        self._add_node(
            disease,
            kind="condition",
            source="medlineplus",
            url=topic.url,
            icd_id=canonical.get("icd_id", ""),
        )

        if canonical.get("matched"):
            self._add_edge(
                topic.title,
                disease,
                "normalized_to",
                source="icd11",
                source_url=canonical.get("url", ""),
                source_section="normalization",
                confidence=round(float(canonical.get("score", 0.0)), 3),
            )

        for alias in topic.aliases:
            self._add_node(alias, kind="alias", source="medlineplus")
            self._add_edge(alias, disease, "alias_of", source="medlineplus", source_url=topic.url, source_section="aliases", confidence=0.95)

        for group in topic.groups:
            self._add_node(group, kind="topic_group", source="medlineplus")
            self._add_edge(disease, group, "classified_as", source="medlineplus", source_url=topic.url, source_section="group", confidence=0.9)

        for site in topic.sites[:8]:
            if site["title"]:
                self._add_node(site["title"], kind="related_resource", source=site["organization"] or "medlineplus")
                self._add_edge(disease, site["title"], "related_to", source="medlineplus", source_url=site["url"] or topic.url, source_section=site["category"] or "site", confidence=0.75)

    def _extract_edges_from_summary(self, topic: MedlineTopic, disease: str) -> None:
        summary = topic.summary
        if not summary:
            return

        symptom_terms = _extract_relevant_terms(summary, ["symptom", "signs", "cause", "causes", "include", "includes"])
        treatment_terms = _extract_relevant_terms(summary, ["treat", "treatment", "therapy", "manage", "management"])
        diagnosis_terms = _extract_relevant_terms(summary, ["diagnosis", "diagnose", "test", "testing", "exam", "screen"])
        risk_terms = _extract_relevant_terms(summary, ["risk", "factor", "cause", "causes", "associated"])
        complication_terms = _extract_relevant_terms(summary, ["complication", "complications", "lead to", "result in"])
        redflag_terms = _extract_relevant_terms(summary, ["emergency", "urgent", "call", "severe"])

        for term in symptom_terms[:10]:
            self._add_node(term, kind="symptom", source="medlineplus")
            self._add_edge(disease, term, "has_symptom", source="medlineplus", source_url=topic.url, source_section="full-summary", confidence=0.72)

        for term in treatment_terms[:10]:
            self._add_node(term, kind="treatment", source="medlineplus")
            self._add_edge(disease, term, "treated_by", source="medlineplus", source_url=topic.url, source_section="full-summary", confidence=0.7)

        for term in diagnosis_terms[:10]:
            self._add_node(term, kind="diagnostic", source="medlineplus")
            self._add_edge(disease, term, "diagnosed_by", source="medlineplus", source_url=topic.url, source_section="full-summary", confidence=0.68)

        for term in risk_terms[:8]:
            self._add_node(term, kind="risk_factor", source="medlineplus")
            self._add_edge(disease, term, "risk_factor", source="medlineplus", source_url=topic.url, source_section="full-summary", confidence=0.6)

        for term in complication_terms[:8]:
            self._add_node(term, kind="complication", source="medlineplus")
            self._add_edge(disease, term, "complication", source="medlineplus", source_url=topic.url, source_section="full-summary", confidence=0.6)

        for term in redflag_terms[:6]:
            self._add_node(term, kind="red_flag", source="medlineplus")
            self._add_edge(disease, term, "red_flag", source="medlineplus", source_url=topic.url, source_section="full-summary", confidence=0.6)

    def build(self, output_csv: str | Path = "Data/medical_kg.csv") -> str:
        topics = self._parse_topics()
        total = len(topics)
        
        print(f"Normalizing {total} topics via ICD-11 (Parallel)...")
        # Use ThreadPoolExecutor to speed up API calls
        topic_to_canonical = {}
        with ThreadPoolExecutor(max_workers=10) as executor:
            future_to_topic = {executor.submit(self.icd.normalize, t.title): t for t in topics}
            count = 0
            for future in as_completed(future_to_topic):
                topic = future_to_topic[future]
                try:
                    canonical = future.result()
                    topic_to_canonical[topic.title] = canonical
                except Exception as e:
                    print(f"Error normalizing {topic.title}: {e}")
                    topic_to_canonical[topic.title] = {"query": topic.title, "matched": False}
                
                count += 1
                if count % 50 == 0:
                    print(f"Progress: {count}/{total} topics normalized...")
                    # Periodic save just in case
                    self.icd.save_cache()

        # Final save
        self.icd.save_cache()
        print("Building graph edges...")
        for topic in topics:
            canonical = topic_to_canonical.get(topic.title, {"query": topic.title, "matched": False})
            self._link_medical_terms(topic, canonical)
            self._extract_edges_from_summary(topic, canonical.get("preferred_label") or topic.title)

        if self.gale_csv_path and self.gale_csv_path.exists():
            print(f"Merging Gale KG data from {self.gale_csv_path}...")
            try:
                gale_df = pd.read_csv(self.gale_csv_path)
                for _, row in gale_df.iterrows():
                    x = str(row.get("x_name", "")).strip()
                    y = str(row.get("y_name", "")).strip()
                    rel = str(row.get("relation", "")).strip()
                    if x and y and rel in {"causes_symptom", "treated_by", "diagnosed_by"}:
                        self._add_node(x, kind="gale_condition", source="gale")
                        self._add_node(y, kind="gale_fact", source="gale")
                        self._add_edge(
                            x,
                            y,
                            rel,
                            source="gale",
                            source_url="",
                            source_section="extracted_triplet",
                            confidence=0.55,
                        )
            except Exception:
                pass

        out_path = _local_path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(self.rows)
        df.to_csv(out_path, index=False)
        meta = {
            "topics": len(topics),
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "output": str(out_path),
        }
        (out_path.parent / "medical_kg.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Success! KG Build Complete. Output: {out_path}")
        return str(out_path)
