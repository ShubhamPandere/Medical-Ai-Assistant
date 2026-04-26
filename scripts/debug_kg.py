import os
import sys
from utils.kg_utils import get_kg
from utils.preprocessing import extract_keywords

def debug_kg(transcript):
    print("--- KG DEBUG START ---")
    kg = get_kg()
    if not kg.graph.number_of_nodes():
        print("ERROR: Knowledge Graph is empty. Check data/critical_kg.csv path.")
        return

    print(f"Graph loaded with {kg.graph.number_of_nodes()} nodes.")
    
    keywords = extract_keywords(transcript)
    print(f"Extracted Keywords: {keywords}")
    
    found_any = False
    for kw in keywords:
        nodes = kg.find_nodes(kw)
        if nodes:
            print(f"MATCH: '{kw}' found nodes -> {nodes}")
            context = kg.get_clinical_context(kw)
            print(f"Context Sample: {context[:200]}...")
            found_any = True
        else:
            print(f"MISS: '{kw}' found no nodes.")

    if not found_any:
        print("FINAL RESULT: No specific KG context found.")
    print("--- KG DEBUG END ---")

if __name__ == "__main__":
    test_text = """
    Patient: I have stomach ache at this place.
    Doctor: Since when it is happening?
    Patient: Approximately for past one month. And I get burning sensation in my stomach. 
    It burns from this place. If I eat something in the evening, my mouth becomes sour. I vomit.
    """
    debug_kg(test_text)
