from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.medlineplus_kg import MedlinePlusKGBuilder


if __name__ == "__main__":
    builder = MedlinePlusKGBuilder(
        xml_path="Data/mplus_topics_2026-04-25.xml",
        gale_csv_path="Data/gale_kg.csv",
    )
    output = builder.build("Data/medical_kg.csv")
    print(output)
