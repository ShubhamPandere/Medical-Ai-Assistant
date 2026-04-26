import fitz
import os
import re
import pandas as pd
from typing import List, Dict
from core._pipeline_common import get_llm
from concurrent.futures import ThreadPoolExecutor

class GaleGraphBuilder:
    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path
        self.triplets = []
        self.llm = get_llm("groq") # Using Llama 3.3 for high-speed extraction

    def extract_text_blocks(self, start_page: int, end_page: int):
        """Extracts text blocks from the PDF and groups by Disease Title."""
        doc = fitz.open(self.pdf_path)
        current_disease = None
        blocks = {}

        for i in range(start_page, min(end_page, len(doc))):
            page = doc.load_page(i)
            text = page.get_text()
            
            # Simple heuristic: Look for capitalized titles or headers
            # In Gale, the title is often at the top or followed by 'Definition'
            lines = text.split('\n')
            for j, line in enumerate(lines):
                line = line.strip()
                if not line: continue
                
                # If we see 'Definition', the previous line was likely the title
                if "Definition" in line and j > 0:
                    current_disease = lines[j-1].strip()
                    if current_disease not in blocks:
                        blocks[current_disease] = {"symptoms": "", "treatments": ""}
                
                if current_disease:
                    if "Causes and symptoms" in line:
                        # Grab next few lines/paragraphs
                        blocks[current_disease]["symptoms"] += "\n".join(lines[j+1:j+20])
                    if "Treatment" in line:
                        blocks[current_disease]["treatments"] += "\n".join(lines[j+1:j+20])
        
        doc.close()
        return blocks

    def extract_triplets_with_llm(self, disease: str, data: Dict):
        """Uses LLM to extract triplets from raw text blocks."""
        if not data["symptoms"] and not data["treatments"]:
            return []

        prompt = (
            f"As a medical data engineer, extract clinical triplets for the disease: '{disease}'.\n"
            f"SYMPTOMS TEXT: {data['symptoms'][:1500]}\n"
            f"TREATMENTS TEXT: {data['treatments'][:1500]}\n\n"
            "Output format: Subject | Relation | Object\n"
            "Relations to use: causes_symptom, treated_by, diagnosed_by\n"
            "Example: Asthma | causes_symptom | Wheezing\n"
            "Return only the triplets, one per line."
        )

        try:
            response = self.llm.invoke(prompt)
            lines = response.content.strip().split('\n')
            triplets = []
            for line in lines:
                parts = line.split('|')
                if len(parts) == 3:
                    triplets.append({
                        "x_name": parts[0].strip(),
                        "relation": parts[1].strip(),
                        "y_name": parts[2].strip(),
                        "display_relation": parts[1].strip().replace("_", " ")
                    })
            return triplets
        except Exception as e:
            print(f"Error extracting for {disease}: {e}")
            return []

    def build(self, start_page=100, end_page=300):
        print(f"Scanning pages {start_page} to {end_page}...")
        blocks = self.extract_text_blocks(start_page, end_page)
        print(f"Found {len(blocks)} disease entries.")

        # Parallel extraction to save time
        all_triplets = []
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(self.extract_triplets_with_llm, d, b) for d, b in blocks.items()]
            for future in futures:
                all_triplets.extend(future.result())

        df = pd.DataFrame(all_triplets)
        output_path = "data/gale_kg.csv"
        df.to_csv(output_path, index=False)
        print(f"Saved {len(df)} triplets to {output_path}")
        return output_path

if __name__ == "__main__":
    pdf = r"d:\Shubham\FYP\LLM_Pipeline_RAG_Based\Data\The-Gale-Encyclopedia-of-Medicine-3rd-Edition-staibabussalamsula.ac_.id_.pdf"
    builder = GaleGraphBuilder(pdf)
    builder.build(start_page=100, end_page=300)
