# RFM Deployment Pipeline

This project contains the production-ready deployment code for the RFM (Recency, Frequency, Monetary) Customer Segmentation model.

## Directory Structure
- `data/`: Place your input dataset (`Online Retail.xlsx`) here.
- `artifacts/`: Stores trained machine learning models (Scaler, PCA, HDBSCAN, GMM). Generated automatically by `pipeline/run.py`.
- `pipeline/`: Contains all data processing and model training scripts.
- `api/`: Contains the FastAPI application for real-time inference.
- `dashboard/`: Contains the Streamlit web dashboard to visualize output.
- `outputs/`: Where the final CSV segmentations are saved.

## Setup Instructions

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Place your raw dataset `Online Retail.xlsx` inside the `data/` folder.

3. Run the training pipeline:
```bash
python pipeline/run.py
```
This will generate model artifacts in `artifacts/` and the final CSV in `outputs/`.

## Running the Dashboard

Launch the interactive Streamlit dashboard:
```bash
streamlit run dashboard/app.py
```

## Running the API

Start the FastAPI inference server:
```bash
uvicorn api.main:app --reload
```
You can access the API documentation at `http://127.0.0.1:8000/docs`. To make predictions, send a POST request with an Excel or CSV file to the `/predict` endpoint.
