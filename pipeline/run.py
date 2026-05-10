import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from pipeline import config
from pipeline.cleaner import load_and_clean_data
from pipeline.features import build_features
from pipeline.segmenter import train_and_save_models

def main():
    print("Starting RFM Pipeline...")
    
    if not config.INPUT_DATA_FILE.exists():
        print(f"Error: Data file not found at {config.INPUT_DATA_FILE}")
        return

    # 1. Clean Data
    df_clean = load_and_clean_data(config.INPUT_DATA_FILE)

    # 2. Feature Engineering
    df_features = build_features(df_clean)

    # 3. Model Training & Serialization
    df_segmented = train_and_save_models(df_features)

    # 4. Save Outputs
    output_cols = ['CustomerID', 'recency', 'frequency', 'monetary', 'cluster_gmm', 'segment_merged']
    final_output = df_segmented[output_cols].copy()
    final_output.to_csv(config.OUTPUT_CSV_FILE, index=False)
    print(f"Pipeline completed. Output saved to {config.OUTPUT_CSV_FILE}")

if __name__ == "__main__":
    main()
