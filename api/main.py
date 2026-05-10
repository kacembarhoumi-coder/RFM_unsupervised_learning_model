# pyrefly: ignore [missing-import]
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import Response
import pandas as pd
import io
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from pipeline.cleaner import load_and_clean_data
from pipeline.features import build_features
from pipeline.segmenter import predict_segments
from pipeline import config

app = FastAPI(title="RFM Segmentation API")

@app.post("/predict")
async def predict_rfm(file: UploadFile = File(...)):
    # Read uploaded file
    content = await file.read()
    
    if file.filename.endswith('.csv'):
        data = pd.read_csv(io.BytesIO(content))
    else:
        data = pd.read_excel(io.BytesIO(content), dtype={"CustomerID": str})
    
    # Save temp file for cleaner
    temp_path = config.DATA_DIR / "temp_upload.xlsx"
    data.to_excel(temp_path, index=False)
    
    # Run pipeline steps
    df_clean = load_and_clean_data(temp_path)
    df_features = build_features(df_clean)
    df_segmented = predict_segments(df_features)
    
    # Cleanup
    temp_path.unlink(missing_ok=True)
    
    # Return CSV
    output_cols = ['CustomerID', 'recency', 'frequency', 'monetary', 'segment_merged']
    csv_data = df_segmented[output_cols].to_csv(index=False)
    
    return Response(
        content=csv_data, 
        media_type="text/csv", 
        headers={"Content-Disposition": "attachment; filename=rfm_predictions.csv"}
    )
