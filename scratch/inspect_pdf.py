import fitz
import sys

def inspect_pdf(pdf_path, pages=20):
    try:
        doc = fitz.open(pdf_path)
        print(f"Total Pages: {len(doc)}")
        
        for i in range(min(pages, len(doc))):
            page = doc.load_page(i)
            text = page.get_text()
            print(f"--- PAGE {i+1} ---")
            print(text[:1000]) # Print first 1000 chars
            print("\n" + "="*50 + "\n")
        doc.close()
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    path = r"d:\Shubham\FYP\LLM_Pipeline_RAG_Based\Data\The-Gale-Encyclopedia-of-Medicine-3rd-Edition-staibabussalamsula.ac_.id_.pdf"
    inspect_pdf(path)
