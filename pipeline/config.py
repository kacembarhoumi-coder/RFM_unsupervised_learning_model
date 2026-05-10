import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'
ARTIFACTS_DIR = BASE_DIR / 'artifacts'
OUTPUTS_DIR = BASE_DIR / 'outputs'

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True)
ARTIFACTS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

# Files
INPUT_DATA_FILE = DATA_DIR / 'Online Retail.xlsx'
OUTPUT_CSV_FILE = OUTPUTS_DIR / 'rfm_segments.csv'

# Models
SCALER_PATH = ARTIFACTS_DIR / 'scaler.pkl'
PCA_PATH = ARTIFACTS_DIR / 'pca.pkl'
GMM_PATH = ARTIFACTS_DIR / 'gmm.pkl'
HDBSCAN_PATH = ARTIFACTS_DIR / 'hdbscan.pkl'
FEATURE_COLS_PATH = ARTIFACTS_DIR / 'feature_cols.pkl'

# Hyperparameters
PCA_COMPONENTS = 8
GMM_COMPONENTS = 8
HDBSCAN_MIN_CLUSTER_SIZE = 50
HDBSCAN_MIN_SAMPLES = 5

# Segment Map
SEGMENT_MAP = {
    0:  'Champions',            
    1:  'Champions',            
    2:  'Loyal',
    3:  'Loyal',
    4:  'Promising - Growing',
    5:  'Promising - Stalling',
    6:  'At-Risk',
    7:  'At-Risk',              
    8:  'Hibernating',
    9:  'Lost',
    10: 'Lost',                 
    11: 'VIP'
}
