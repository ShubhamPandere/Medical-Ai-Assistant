from __future__ import annotations

from pathlib import Path
from collections import Counter

import pandas as pd
import networkx as nx

class ClinicalKG:
    def __init__(self, path='Data/medical_kg.csv'):
        self.path = path
        self.graph = nx.MultiDiGraph()
        self.node_map = {}
        self._load_graph()

    def _load_graph(self):
        abs_path = Path(self.path).resolve()
        if not abs_path.exists():
            fallback = Path("Data/gale_kg.csv").resolve()
            abs_path = fallback if fallback.exists() else abs_path
        if not abs_path.exists():
            return
        try:
            df = pd.read_csv(abs_path, low_memory=False)
            for _, row in df.iterrows():
                x, y = str(row.get('x_name', '')).strip(), str(row.get('y_name', '')).strip()
                rel = str(row.get('relation', row.get('display_relation', ''))).strip()
                display = str(row.get('display_relation', rel)).replace("_", " ")
                if not x or not y or not rel:
                    continue
                attrs = {k: row.get(k) for k in row.index if k not in {'x_name', 'y_name', 'relation', 'display_relation'}}
                self.graph.add_edge(x, y, relation=rel, display_relation=display, **attrs)
                self.node_map[x.lower()] = x
                self.node_map[y.lower()] = y
        except Exception as e:
            print(f"KG Load Error: {e}")

    def find_nodes(self, query_text):
        """Purely algorithmic search without hardcoding."""
        query_text = query_text.lower().strip()
        if len(query_text) < 3: return []
        
        matches = []
        # Exact match
        if query_text in self.node_map:
            matches.append(self.node_map[query_text])
        
        # Substring match if no exact match
        if not matches:
            for lower_name, original_name in self.node_map.items():
                if query_text in lower_name:
                    matches.append(original_name)
                    if len(matches) > 3: break
        return list(set(matches))

    def get_raw_candidates(self, symptom_list: list) -> list:
        """Finds all potential diseases connected to a list of symptoms."""
        all_candidates = []
        for s in symptom_list:
            nodes = self.find_nodes(s)
            for node in nodes:
                for disease, _, data in self.graph.in_edges(node, data=True):
                    rel = str(data.get('relation', '')).lower()
                    if rel not in {'has_symptom', 'causes_symptom', 'normalized_to'}:
                        continue
                    all_candidates.append({
                        "disease": disease,
                        "symptom": node,
                        "relation": data.get('display_relation', rel),
                        "source": data.get("source", ""),
                        "source_url": data.get("source_url", ""),
                        "confidence": data.get("confidence", None),
                    })
        return all_candidates

    def get_clinical_context(self, query_text: str, limit: int = 8) -> str:
        nodes = self.find_nodes(query_text)
        parts = []
        for node in nodes[:3]:
            for _, nbr, data in self.graph.out_edges(node, data=True):
                parts.append(f"{node} -> {data.get('display_relation', data.get('relation', 'related to'))} -> {nbr}")
                if len(parts) >= limit:
                    return "\n".join(parts)
            for nbr, _, data in self.graph.in_edges(node, data=True):
                parts.append(f"{nbr} -> {data.get('display_relation', data.get('relation', 'related to'))} -> {node}")
                if len(parts) >= limit:
                    return "\n".join(parts)
        return "\n".join(parts)

KG = None
def get_kg(force_reload=False):
    global KG
    if KG is None or force_reload:
        KG = ClinicalKG()
    return KG
