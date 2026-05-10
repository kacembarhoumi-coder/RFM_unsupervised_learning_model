import pandas as pd
import numpy as np
from pipeline import config

def load_and_clean_data(file_path):
    print(f"Loading data from {file_path}...")
    # Load data
    data = pd.read_excel(file_path, dtype={"CustomerID": str})
    df = data.copy()
    
    # Cleaning
    print("Cleaning data...")
    df = df.dropna(subset=['CustomerID'])
    df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
    df = df[df['Quantity'] > 0]
    df = df[df['UnitPrice'] > 0]
    
    # Feature engineering for basics
    df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
    
    print("Dataset cleaned successfully.")
    return df
