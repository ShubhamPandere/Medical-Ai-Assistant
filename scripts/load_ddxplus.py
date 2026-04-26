import pandas as pd
from datasets import load_dataset
import os

def load_ddxplus(sample_size=100):
    print(f"Loading DDXPlus dataset in STREAMING mode (grabbing {sample_size} rows)...")
    
    try:
        # Using streaming=True ensures we don't download the whole 671MB
        dataset = load_dataset("aai530-group6/ddxplus", split="train", streaming=True)
        
        # Take only the first N samples
        samples = list(dataset.take(sample_size))
        df = pd.DataFrame(samples)
        
        output_path = 'data/ddxplus_sample.csv'
        df.to_csv(output_path, index=False)
        print(f"Successfully saved {len(df)} rows to {output_path} without downloading the full dataset.")
        
    except Exception as e:
        print(f"Error loading DDXPlus: {e}")
        print("Tip: Ensure 'datasets' is installed and your internet connection is active.")

if __name__ == "__main__":
    if not os.path.exists('data'):
        os.makedirs('data')
    load_ddxplus()
