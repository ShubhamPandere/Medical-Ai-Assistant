import os
import sys
from pathlib import Path
import xml.etree.ElementTree as ET
from utils.icd11_client import ICD11Client

def test_diag():
    print("Testing MedlinePlus XML Parsing...")
    xml_path = Path("Data/mplus_topics_2026-04-25.xml")
    if not xml_path.exists():
        print(f"ERROR: {xml_path} not found")
        return
    
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        topics = root.findall("health-topic")
        print(f"SUCCESS: Found {len(topics)} topics.")
    except Exception as e:
        print(f"XML ERROR: {e}")

    print("\nTesting ICD-11 Auth...")
    icd = ICD11Client()
    try:
        token = icd._get_token()
        print(f"SUCCESS: Got token (length {len(token)})")
        
        match = icd.normalize("Tuberculosis")
        print(f"SUCCESS: Normalized 'Tuberculosis' -> {match}")
    except Exception as e:
        print(f"ICD ERROR: {e}")

if __name__ == "__main__":
    test_diag()
